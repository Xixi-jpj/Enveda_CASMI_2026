import pandas as pd
import numpy as np

from collections.abc import Iterator, Sequence
import hashlib
import json
from numbers import Integral, Real
from pathlib import Path
from tqdm.auto import tqdm
from rdkit import Chem, rdBase
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize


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


def canonicalize_smiles(df_spectra: pd.DataFrame) -> pd.DataFrame:
    """Canonicalize SMILES by tautomer while retaining spectrum indices.

    Process each distinct input SMILES once. Enumerate its tautomers,
    select the canonical tautomer, remove stereochemistry, and generate
    canonical SMILES and the first block of its InChIKey. Incomplete
    enumeration is reported for review without emitting a canonical
    structure. Requires RDKit 2026.03.3.

    Parameters
    ----------
    df_spectra : pandas.DataFrame
        One spectrum per row. Requires 'normalized_smiles', containing
        hashable scalar values, normally nonempty SMILES strings.
        Missing values, non-string scalars, and invalid SMILES are
        retained as failed groups. Spectrum identifiers are taken
        from the input index, not row positions. Other columns are
        ignored.

    Returns
    -------
    canonicalized : pandas.DataFrame
        One row per distinct original 'normalized_smiles' value, with
        columns in this order:

        * 'normalized_smiles': the original grouping value. Missing
          values are combined into one missing-value group.
        * 'indices': a list of original input index labels.
        * 'canonicalized_smiles': canonical tautomer SMILES with
          stereochemistry removed; missing unless status is 'ok'.
        * 'canonicalized_inchikey14': the first 14-character InChIKey
          block of that structure; missing unless status is 'ok'.
        * 'status': 'ok' on success, 'failed' on an input or processing
          error, or 'needs_review' when enumeration is incomplete.
        * 'stage': the stage at which processing failed or stopped;
          None on success. Stages are 'input', 'parse',
          'tautomer_enumeration', 'canonical_selection', 'remove_stereo',
          'smiles_output', and 'inchikey_output'.
        * 'tautomer_status': RDKit's enumeration status as a string,
          or missing if enumeration did not return a result.
        * 'num_tautomers': the number of enumerated tautomers, including
          partial results. Uses nullable Int64; missing if unavailable.
        * 'error': the exception type and message for failed groups,
          an explanation for incomplete enumeration, or None on success.

        Groups follow their first appearance in the input. Index lists
        preserve input row order and duplicate labels; MultiIndex labels
        are stored as tuples. Unused categorical levels are ignored.
        The result has a new RangeIndex. Empty input returns the same
        nine columns with zero rows.

    Raises
    ------
    KeyError
        If 'normalized_smiles' is missing.
    RuntimeError
        If the installed RDKit version is not 2026.03.3.
    TypeError
        If input values are unhashable and cannot be grouped.

    Notes
    -----
    Uses RDKit's default tautomer rules and enumeration limits, with
    stereo reassignment disabled during enumeration. Stereochemistry
    is removed after canonical tautomer selection. Isomeric SMILES
    preserves any remaining isotope labels; the default enumeration
    rules can remove isotopic hydrogens at tautomeric centers. No
    explicit salt stripping, largest-fragment selection, or charge
    neutralization is performed.

    Grouping uses the original values without trimming whitespace or
    canonicalizing them first. Different input strings that produce
    the same canonical structure remain separate output rows.
    ValueError and RuntimeError during per-group processing are recorded;
    grouping errors and other unexpected exceptions propagate.
    RDKit log messages are temporarily suppressed during processing,
    and tqdm displays progress over input groups. The input is not
    modified, and no spectrum rows are dropped from the index lists.
    """
    # Validate the required column and pinned RDKit version.
    if "normalized_smiles" not in df_spectra.columns:
        raise KeyError("Missing required columns: ['normalized_smiles']")

    if rdBase.rdkitVersion != "2026.03.3":
        raise RuntimeError(
            "RDKit 2026.03.3 is required; "
            f"found {rdBase.rdkitVersion}."
        )

    # Group raw SMILES while preserving index labels without type inference.
    working = df_spectra[["normalized_smiles"]].reset_index(drop=True).copy()
    working["row_index"] = pd.Series(df_spectra.index.tolist(), dtype=object)
    grouped = working.groupby(
        "normalized_smiles",
        as_index=False,
        sort=False,
        dropna=False,
        observed=True,
    ).agg(indices=("row_index", list))

    # Inspect enumeration status before selecting a canonical tautomer.
    enumerator = rdMolStandardize.TautomerEnumerator()
    enumerator.SetReassignStereo(False)
    completed_status = rdMolStandardize.TautomerEnumeratorStatus.Completed

    empty_record = {
        "canonicalized_smiles": None,
        "canonicalized_inchikey14": None,
        "status": "failed",
        "stage": None,
        "tautomer_status": None,
        "num_tautomers": None,
        "error": None,
    }

    records = []

    # Suppress RDKit messages only within this block, keeping progress readable.
    with rdBase.BlockLogs():
        for smiles in tqdm(
            grouped["normalized_smiles"],
            total=len(grouped),
            desc="Canonicalizing SMILES",
            unit="mol",
        ):
            record = empty_record.copy()
            stage = "input"

            try:
                # Validate each raw grouping value before parsing it.
                if not isinstance(smiles, str):
                    raise ValueError("SMILES is missing or is not a string.")

                if not smiles.strip():
                    raise ValueError("SMILES is empty or contains only whitespace.")

                # Parse and sanitize the molecule with RDKit's defaults.
                stage = "parse"
                mol = Chem.MolFromSmiles(smiles)

                if mol is None:
                    raise ValueError("MolFromSmiles returned None.")

                if mol.GetNumAtoms() == 0:
                    raise ValueError("The molecule contains no atoms.")

                # Keep partial enumeration metadata for records needing review.
                stage = "tautomer_enumeration"
                enumeration = enumerator.Enumerate(mol)

                record["tautomer_status"] = str(enumeration.status)
                record["num_tautomers"] = len(enumeration)

                if enumeration.status != completed_status:
                    # An unfinished search does not imply an invalid molecule.
                    record["status"] = "needs_review"
                    record["error"] = (
                        "Tautomer enumeration did not complete: "
                        f"{enumeration.status}."
                    )

                else:
                    if len(enumeration) == 0:
                        raise ValueError("Tautomer enumeration returned no molecules.")

                    # Select a canonical tautomer only after complete enumeration.
                    stage = "canonical_selection"
                    mol = enumerator.PickCanonical(enumeration)

                    if mol is None or mol.GetNumAtoms() == 0:
                        raise ValueError("No valid canonical tautomer was selected.")

                    # Remove stereochemistry from the selected tautomer.
                    stage = "remove_stereo"
                    Chem.RemoveStereochemistry(mol)

                    stage = "smiles_output"
                    canonical_smiles = Chem.MolToSmiles(
                        mol,
                        canonical=True,
                        isomericSmiles=True,
                    )

                    if not canonical_smiles:
                        raise ValueError("Canonical SMILES is empty.")

                    stage = "inchikey_output"
                    inchikey = Chem.MolToInchiKey(mol)

                    if not inchikey:
                        raise ValueError("InChIKey generation failed.")

                    key14 = inchikey.split("-")[0]

                    if len(key14) != 14:
                        raise ValueError(
                            f"Invalid first InChIKey block: {inchikey}"
                        )

                    # Publish canonical outputs together only after full success.
                    record.update(
                        canonicalized_smiles=canonical_smiles,
                        canonicalized_inchikey14=key14,
                        status="ok",
                    )

            except (ValueError, RuntimeError) as exc:
                record["status"] = "failed"
                record["error"] = f"{type(exc).__name__}: {exc}"

            if record["status"] != "ok":
                record["stage"] = stage

            # Append exactly one record per original SMILES group.
            records.append(record)

    # Preserve the complete output schema even when the input is empty.
    report = pd.DataFrame(records, columns=list(empty_record))
    report["num_tautomers"] = report["num_tautomers"].astype("Int64")

    return pd.concat([grouped, report], axis=1)


def build_structure_fingerprints(
    df_index: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build Morgan fingerprints and combine matching structure records.

    Compute one binary fingerprint per distinct canonical SMILES using
    radius 2, 2048 bits, no chirality, and no count simulation. Combine
    successful records only when both their supplied structure keys
    and all fingerprint bits match exactly.

    Parameters
    ----------
    df_index : pandas.DataFrame
        Structure records, normally returned by canonicalize_smiles.
        Requires 'canonicalized_inchikey14', 'canonicalized_smiles', and
        'indices'. Structure keys must be hashable, normally strings;
        SMILES values must be hashable scalars, normally nonempty
        strings. Each 'indices' value must be an ordered sequence of
        spectrum index labels, such as a list, tuple, or 1-D array.
        Wrap scalar labels, including strings, in a sequence.
        Duplicate labels and empty sequences are retained.

        If 'status' is present, only rows equal to 'ok' are processed.
        All selected rows must have nonmissing structure keys and
        SMILES values. The input DataFrame's own index is not used as
        a spectrum identifier.

    Returns
    -------
    df_fingerprints : pandas.DataFrame
        One row per distinct (structure key, fingerprint) pair, with
        columns in this order:

        * 'fingerprint': a 1-D numpy.ndarray of 2048 binary uint8 values.
        * 'canonicalized_inchikey14': the supplied structure key.
        * 'canonicalized_smiles_list': distinct successful SMILES in
          their first-appearance order within this group.
        * 'indices': input index-label sequences concatenated in source
          row order, preserving their internal order and duplicates.

        Groups follow their first appearance among successful input
        rows. A structure key alone need not be unique in this table.
    df_issues : pandas.DataFrame
        One row per selected input record whose fingerprint generation
        failed, in source row order. Columns are
        'canonicalized_inchikey14', 'canonicalized_smiles_list' (a
        one-element list), 'indices', and 'error'. The error records
        the exception type and message. Repeated failures are not
        merged. Rows excluded by the input 'status' filter do not
        appear in either output.

        Both tables have a new RangeIndex and retain their complete
        column schemas when empty.

    Raises
    ------
    KeyError
        If a required column is missing.
    ValueError
        If a selected row has a missing canonical SMILES or structure key.
    TypeError
        If keys or SMILES are unhashable, or an index-label sequence
        cannot be iterated.

    Notes
    -----
    Supplied SMILES are parsed and sanitized by RDKit but are not
    canonicalized by tautomer again. Structure keys are neither
    recomputed nor checked against their SMILES. This function does
    not enforce an RDKit version; use a consistent version when
    building training labels and candidate fingerprints.

    Successful fingerprints and ValueError/RuntimeError failures are
    cached per distinct SMILES for this call. Those failures become
    issue rows; setup errors and other unexpected exceptions propagate.
    RDKit logs are temporarily suppressed while generating fingerprints,
    and tqdm reports progress. Packed bits are used only for exact
    grouping; the returned fingerprints remain unpacked uint8 arrays.

    The input is not modified. Concatenated index lists do not restore
    the original spectrum order across previously grouped records.
    Identical fingerprints alone do not establish structural identity,
    so records with different supplied keys always remain separate.
    """
    key_col = "canonicalized_inchikey14"
    smiles_col = "canonicalized_smiles"

    # Validate columns before selecting successful canonicalization records.
    required_columns = [key_col, smiles_col, "indices"]
    missing = [name for name in required_columns if name not in df_index.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")

    if "status" in df_index.columns:
        source = df_index.loc[
            df_index["status"] == "ok",
            required_columns,
        ].copy()
    else:
        source = df_index[required_columns].copy()

    if source[[key_col, smiles_col]].isna().any().any():
        raise ValueError("Selected records contain missing canonical SMILES or keys.")

    # Keep the fingerprint specification fixed across all selected records.
    fp_generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=2,
        fpSize=2048,
        includeChirality=False,
        countSimulation=False,
    )

    # Cache both successes and failures for each distinct SMILES.
    fp_cache = {}
    fp_errors = {}

    unique_smiles = source[smiles_col].drop_duplicates()

    # Suppress RDKit messages only while generating fingerprints.
    with rdBase.BlockLogs():
        for smiles in tqdm(
            unique_smiles,
            total=len(unique_smiles),
            desc="Generating fingerprints",
            unit="mol",
        ):
            try:
                if not isinstance(smiles, str) or not smiles.strip():
                    raise ValueError("Canonical SMILES must be a nonempty string.")

                mol = Chem.MolFromSmiles(smiles)

                if mol is None or mol.GetNumAtoms() == 0:
                    raise ValueError("Canonical SMILES could not be parsed as a molecule.")

                fp_cache[smiles] = fp_generator.GetFingerprintAsNumPy(mol).astype(
                    np.uint8, copy=False
                )

            except (ValueError, RuntimeError) as exc:
                fp_errors[smiles] = f"{type(exc).__name__}: {exc}"

    # Group only records sharing both the supplied key and every fingerprint bit.
    fingerprint_groups = {}
    issue_records = []

    for row in tqdm(
        source.itertuples(index=False),
        total=len(source),
        desc="Grouping fingerprints",
        unit="record",
    ):
        key = row.canonicalized_inchikey14
        smiles = row.canonicalized_smiles
        indices = list(row.indices)

        # Report each failed source record without dropping its spectrum indices.
        if smiles in fp_errors:
            issue_records.append(
                {
                    "canonicalized_inchikey14": key,
                    "canonicalized_smiles_list": [smiles],
                    "indices": indices,
                    "error": fp_errors[smiles],
                }
            )
            continue

        fp = fp_cache[smiles]

        # Packing the fixed-length bit vector preserves exact equality.
        merge_key = (key, np.packbits(fp).tobytes())

        if merge_key not in fingerprint_groups:
            fingerprint_groups[merge_key] = {
                "fingerprint": fp.copy(),
                "canonicalized_inchikey14": key,
                "canonicalized_smiles_list": [],
                "indices": [],
            }

        merged = fingerprint_groups[merge_key]

        merged["canonicalized_smiles_list"].append(smiles)

        # Concatenate each source list without sorting or deduplicating labels.
        merged["indices"].extend(indices)

    # Deduplicate SMILES within each group, preserving first appearance.
    for record in fingerprint_groups.values():
        record["canonicalized_smiles_list"] = list(
            dict.fromkeys(record["canonicalized_smiles_list"])
        )

    # Keep complete output schemas when no records succeed or fail.
    df_fingerprints = pd.DataFrame(
        list(fingerprint_groups.values()),
        columns=[
            "fingerprint",
            "canonicalized_inchikey14",
            "canonicalized_smiles_list",
            "indices",
        ],
    )

    df_issues = pd.DataFrame(
        issue_records,
        columns=[
            "canonicalized_inchikey14",
            "canonicalized_smiles_list",
            "indices",
            "error",
        ],
    )

    return df_fingerprints, df_issues


def merge_fingerprints(
    df_clean: pd.DataFrame,
    df_fingerprint: pd.DataFrame,
) -> pd.DataFrame:
    """Attach fingerprint labels to spectra by their original index labels.

    Parameters
    ----------
    df_clean : pandas.DataFrame
        One spectrum per row, with a unique index. Supports ordinary
        Index and MultiIndex labels, including explicitly supplied
        missing labels. No particular spectrum columns are required.
    df_fingerprint : pandas.DataFrame
        Label records, normally returned by build_structure_fingerprints.
        Requires 'indices', 'fingerprint', 'canonicalized_inchikey14',
        and 'canonicalized_smiles_list'. Each 'indices' value must be
        a list, tuple, or 1-D array of full spectrum index labels,
        even for a single string label. MultiIndex labels must be
        tuples. Empty sequences are ignored; a sequence containing
        None or NaN still supplies an actual index label.

        Each spectrum label may occur at most once across all sequences,
        including labels absent from df_clean. The label table's own
        index is ignored. Extra columns are not copied.

    Returns
    -------
    df_merged : pandas.DataFrame
        A new table retaining all spectrum rows, their order, and the
        original index and names. The columns 'fingerprint',
        'canonicalized_inchikey14', and 'canonicalized_smiles_list' are
        appended in that order, replacing any existing columns of the
        same names. Other spectrum columns are preserved.

        Unmatched spectra have missing label values. Label records
        referring only to spectra absent from df_clean add no rows.
        Empty inputs still produce the complete set of label columns.

    Raises
    ------
    KeyError
        If a required label-table column is missing.
    pandas.errors.MergeError
        If the spectrum index is not unique, or an index label occurs
        more than once in the expanded label mapping.
    TypeError
        If an index-label sequence has no length, or its labels are
        unhashable and cannot be aligned.

    Notes
    -----
    Alignment uses complete index labels, not row positions or
    MultiIndex level names. No fingerprint generation or validation
    is performed here. Neither input table is modified in place, but
    the nested fingerprint arrays and SMILES lists are not deep-copied
    and may be shared between inputs and output rows.
    """
    label_columns = [
        "fingerprint",
        "canonicalized_inchikey14",
        "canonicalized_smiles_list",
    ]

    required_columns = ["indices", *label_columns]
    missing = [
        name for name in required_columns if name not in df_fingerprint.columns
    ]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")

    if not df_clean.index.is_unique:
        raise pd.errors.MergeError("df_clean must have a unique spectrum index.")

    # Empty sequences must not become the artificial NaN rows made by explode.
    has_indices = df_fingerprint["indices"].map(len).gt(0)
    label_mapping = (
        df_fingerprint.loc[has_indices, required_columns]
        .explode("indices")
        .set_index("indices")
    )

    if not label_mapping.index.is_unique:
        raise pd.errors.MergeError(
            "Each spectrum index may occur only once in fingerprint indices."
        )

    # Treat MultiIndex tuples as full labels rather than joining by level names.
    target_index = pd.Index(
        df_clean.index.tolist(), dtype=object, tupleize_cols=False
    )
    aligned = label_mapping.reindex(target_index)

    # Assign by position after alignment to preserve the original spectrum index.
    df_merged = df_clean.drop(columns=label_columns, errors="ignore")
    for column in label_columns:
        df_merged[column] = aligned[column].to_numpy(dtype=object)

    return df_merged


def split_by_structure(
    df_merge: pd.DataFrame,
    test_size: float = 0.05,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split labeled spectra into training and local test sets by structure.

    Keep all usable spectra with the same 'canonicalized_inchikey14'
    in one partition, regardless of their library, adduct, collision
    energy, or fingerprint differences. Sample test structures from
    sorted unique keys using a local NumPy generator with seed 42.

    Parameters
    ----------
    df_merge : pandas.DataFrame
        One spectrum per row, normally returned by merge_fingerprints.
        Requires 'canonicalized_inchikey14' and 'fingerprint'. Structure
        keys are expected to be strings. A row is usable when neither
        of these two cells is missing; other columns do not affect
        eligibility. Missing-label rows are excluded from both sets,
        even when other rows of the same structure are usable.
    test_size : float, default 0.05
        Requested fraction of distinct usable structures assigned to
        the local test set, not the fraction of spectra. Must be a
        finite real number strictly between 0 and 1; booleans are
        rejected. The test structure count is
        ceil(number_of_usable_structures * test_size). At least one
        structure must remain in each partition.

    Returns
    -------
    df_train : pandas.DataFrame
        Usable spectra assigned to training. Preserves all original
        columns, index labels and names, and relative input row order.
    df_test : pandas.DataFrame
        Usable spectra assigned to the local test set, with the same
        preservation rules. No structure key occurs in both sets.
    df_split : pandas.DataFrame
        One row per distinct usable structure, sorted by key, with a
        new RangeIndex and columns 'canonicalized_inchikey14' and
        'split'. The latter contains 'train' or 'test'. Structures
        with no usable spectra do not appear in this mapping.

    Raises
    ------
    TypeError
        If test_size is not a real number or is a boolean, or structure
        keys cannot be deduplicated and sorted.
    ValueError
        If test_size is nonfinite or outside (0, 1), fewer than two
        usable structures remain, or rounding the test count leaves
        no training structures. Empty input also raises this error.
    KeyError
        If a required column is missing.

    Notes
    -----
    Only cell-level missingness is checked. This function does not
    validate key format, fingerprint length, binary values, or missing
    elements inside an array. It does not stratify by library, adduct,
    or other metadata. Rounding and unequal spectrum counts per
    structure mean the resulting spectrum fraction can differ from
    test_size.

    For the same usable key set, test_size, and NumPy environment,
    structure assignments are reproducible even if input rows are
    reordered. Changing the key set can change existing assignments;
    save df_split to reuse a particular partition. The local generator
    does not change NumPy's global random state.

    Prints the excluded spectrum count and the structure/spectrum
    counts of both partitions. The input is not modified. Duplicate
    index labels and MultiIndex labels are preserved, so index labels
    need not be disjoint across the outputs; structure keys are.
    Nested objects, such as fingerprint arrays, are not deep-copied.
    """
    key_col = "canonicalized_inchikey14"

    # Validate the structure fraction and required columns.
    if isinstance(test_size, bool) or not isinstance(test_size, Real):
        raise TypeError("test_size must be a real number, not a boolean.")
    if not np.isfinite(test_size) or not 0 < test_size < 1:
        raise ValueError("test_size must be finite and strictly between 0 and 1.")

    required_columns = [key_col, "fingerprint"]
    missing = [name for name in required_columns if name not in df_merge.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")

    # Exclude only rows missing a structure key or fingerprint cell.
    usable = df_merge[required_columns].notna().all(axis=1)
    df_valid = df_merge.loc[usable]

    n_excluded = int((~usable).sum())

    # Sort unique keys so row order does not affect the sampled structures.
    structure_keys = np.array(sorted(df_valid[key_col].unique()))

    n_structures = len(structure_keys)

    if n_structures < 2:
        raise ValueError("At least two distinct structures with labels are required.")

    # Round up the test count, requiring a nonempty training partition.
    n_test = int(np.ceil(n_structures * test_size))

    if n_test >= n_structures:
        raise ValueError("test_size leaves no training structures after rounding.")

    # Use a local generator without altering NumPy's global random state.
    rng = np.random.default_rng(42)
    test_keys = rng.permutation(structure_keys)[:n_test]

    # Boolean selection preserves row order and original index labels.
    is_test = df_valid[key_col].isin(test_keys)

    df_train = df_valid.loc[~is_test].copy()
    df_test = df_valid.loc[is_test].copy()

    # Record every usable structure's assignment for saving and reuse.
    df_split = pd.DataFrame({key_col: structure_keys})
    df_split["split"] = np.where(
        df_split[key_col].isin(test_keys),
        "test",
        "train",
    )

    print(
        "Excluded spectra with missing structure keys or fingerprints: "
        f"{n_excluded:,}."
    )
    print(
        f"Training set: {n_structures - n_test:,} structures, "
        f"{len(df_train):,} spectra."
    )
    print(
        f"Local test set: {n_test:,} structures, {len(df_test):,} spectra."
    )

    return df_train, df_test, df_split


_SPECTRUM_INPUT_COLUMNS = (
    "ms2_mzs", "ms2_normalized_intensities", "precursor_mz",
    "adduct", "ionization_mode", "collision_energy_ev",
)

_SPECTRUM_ISSUE_COLUMNS = (
    "path", "file_position", "row_index", "canonicalized_inchikey14",
    "field", "issue_code", "severity", "action", "message",
)

_SPECTRUM_CONFIG_FIELDS = {
    "feature_version", "adduct_to_id", "precursor_scale", "energy_scale",
    "energy_count_scale", "include_quality_features", "max_peaks",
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
    if config["include_quality_features"]:
        names.extend(["base_peak_log10", "base_peak_missing", "peak_count_log1p"])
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
        "canonicalized_inchikey14": row.get("canonicalized_inchikey14"),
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
    if isinstance(version, bool) or not isinstance(version, Integral) or version != 3:
        raise ValueError("Unsupported feature configuration; regenerate it with fit_feature_config.")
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
    if not isinstance(config["include_quality_features"], bool):
        raise ValueError("include_quality_features must be a boolean.")
    names = _metadata_feature_names(config)
    if config["metadata_dim"] != len(names):
        raise ValueError("metadata_dim must agree with the metadata configuration.")
    if config["metadata_features"] != names:
        raise ValueError("metadata_features must agree with the encoded column order.")
    return adduct_map


def _encode_spectrum_metadata(
    out: np.ndarray, precursor: float, adduct, ion_mode, raw_energy, config: dict,
    *, base_peak_intensity=None, peak_count: int = 0,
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

    if config["include_quality_features"]:
        if _missing_scalar(base_peak_intensity):
            out[-2] = 1
        else:
            base_peak = float(base_peak_intensity)
            if not np.isfinite(base_peak) or base_peak <= 0:
                raise ValueError("base_peak_intensity must be finite and positive, or missing.")
            out[-3] = np.log10(base_peak)
        out[-1] = np.log1p(peak_count)


def fit_feature_config(
    df_train: pd.DataFrame | str | Path,
    *,
    read_batch_size: int = 4096,
    include_quality_features: bool = True,
) -> dict:
    """Configure peak and Fourier features using the training adduct vocabulary.

    Parameters
    ----------
    df_train : pandas.DataFrame, str or pathlib.Path
        Nonempty training table or training Parquet path. Only the 'adduct'
        column is read. Nonempty, whitespace-trimmed string labels enter the
        vocabulary; malformed labels are excluded and reported later by
        validate_spectra. Fingerprints and peak arrays are not loaded here.
    read_batch_size : int, default 4096
        Maximum rows per Arrow read when df_train is a Parquet path.
    include_quality_features : bool, default True
        Append log10(base_peak_intensity), its missing flag, and log1p of
        the original peak count. False omits these three quality features.

    Returns
    -------
    config : dict
        JSON-serializable version-3 peak, condition and Fourier settings.
        'adduct_to_id' maps sorted, case-sensitive training labels to IDs
        starting at 1.
        ID 0 is reserved for missing or unseen labels, including when the
        entire training column is missing. 'precursor_scale', 'energy_scale',
        and 'energy_count_scale' default to 2000, 100, and 10 respectively.
        'metadata_features' names every metadata column. 'metadata_dim' is
        len(adduct_to_id) + 13 with quality features, or + 10 without them.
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
        If df_train has an unsupported type or include_quality_features
        is not a boolean.
    ValueError
        If the training table is empty or read_batch_size is invalid.

    Notes
    -----
    Only the adduct vocabulary is learned from the data. Scaling constants
    are fixed. Save the returned configuration and reuse it for every training
    batch, validation, local testing, and inference. Earlier configuration
    versions must be regenerated rather than combined with version-3 batches.
    """
    if isinstance(read_batch_size, bool) or not isinstance(read_batch_size, Integral) or read_batch_size < 1:
        raise ValueError("read_batch_size must be a positive integer.")
    if not isinstance(include_quality_features, bool):
        raise TypeError("include_quality_features must be a boolean.")

    names = set()
    row_count = 0

    def collect_labels(values):
        nonlocal row_count
        row_count += len(values)
        names.update(value.strip() for value in values if isinstance(value, str) and value.strip())

    if isinstance(df_train, pd.DataFrame):
        if "adduct" not in df_train:
            raise KeyError("Missing required columns: ['adduct']")
        collect_labels(df_train["adduct"])
    elif isinstance(df_train, (str, Path)):
        import pyarrow.parquet as pq

        with pq.ParquetFile(df_train) as parquet:
            if "adduct" not in parquet.schema_arrow.names:
                raise KeyError("Missing required columns: ['adduct']")
            for batch in parquet.iter_batches(batch_size=int(read_batch_size), columns=["adduct"]):
                collect_labels(batch.column(0).to_pylist())
    else:
        raise TypeError("df_train must be a DataFrame or a Parquet path.")
    if not row_count:
        raise ValueError("Cannot fit feature configuration on an empty training table.")

    names = sorted(names)
    adduct_to_id = {name: i for i, name in enumerate(names, start=1)}

    config = {
        "feature_version": 3,
        "adduct_to_id": adduct_to_id,
        "precursor_scale": 2000.0,
        "energy_scale": 100.0,
        "energy_count_scale": 10.0,
        "include_quality_features": include_quality_features,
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
        values = np.asarray(row["fingerprint"])
        if values.shape != (2048,) or values.dtype.kind not in "buif" or not ((values == 0) | (values == 1)).all():
            raise ValueError("fingerprint must contain exactly 2048 binary values.")
        return values

    def read_quality():
        value = row.get("base_peak_intensity")
        if not _missing_scalar(value):
            value = float(value)
            if not np.isfinite(value) or value <= 0:
                raise ValueError("base_peak_intensity must be finite and positive, or missing.")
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
        if config["include_quality_features"]:
            check("base_peak_intensity", read_quality)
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
                base_peak_intensity=row.get("base_peak_intensity"), peak_count=len(mz),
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


def iter_spectra(
    path: str | Path,
    *,
    read_batch_size: int = 256,
    include_targets: bool = True,
) -> Iterator[dict]:
    """Stream individual MS/MS spectra from a Parquet file in file order.

    Parameters
    ----------
    path : str or pathlib.Path
        Parquet file containing paired peak arrays, precursor_mz, adduct,
        ionization_mode, and collision_energy_ev.
    read_batch_size : int, default 256
        Maximum rows per Arrow read. Model batches may have a different size.
    include_targets : bool, default True
        Read the fingerprint column for supervised training or validation.
        Set to False when reading an unlabeled prediction file.

    Yields
    ------
    spectrum : dict
        The six input fields, row_index, and optionally fingerprint, all from
        the same row. row_index is the saved pandas index label, or the
        zero-based file position if the file has no stored index. Also includes
        the absolute path and zero-based file_position, which is unique even
        when saved index labels repeat. If present, base_peak_intensity and
        canonicalized_inchikey14 are read. The structure key is for sampling
        and association only. Instrument, source, SMILES, and original energy
        columns are never read. This function reads rows without validating
        them; validate_spectra and collate_spectra perform the input checks.

    Raises
    ------
    KeyError
        If the file is missing a requested column.
    ValueError
        If read_batch_size is not a positive integer.
    """
    import pyarrow.parquet as pq

    if (
        isinstance(read_batch_size, bool) or not isinstance(read_batch_size, Integral)
        or read_batch_size < 1
    ):
        raise ValueError("read_batch_size must be a positive integer.")
    if not isinstance(include_targets, bool):
        raise TypeError("include_targets must be a boolean.")

    columns = list(_SPECTRUM_INPUT_COLUMNS)
    if include_targets:
        columns.append("fingerprint")

    resolved_path = str(Path(path).resolve())
    with pq.ParquetFile(resolved_path) as parquet:
        schema = parquet.schema_arrow
        missing = [name for name in columns if name not in schema.names]
        if missing:
            raise KeyError(f"Missing required columns: {missing}")

        columns.extend(name for name in ("base_peak_intensity", "canonicalized_inchikey14") if name in schema.names)

        # A pandas RangeIndex may exist only in the file's schema metadata.
        index_columns = (schema.pandas_metadata or {}).get("index_columns", [])
        has_index_field = any(isinstance(col, str) for col in index_columns)
        range_info = next((col for col in index_columns if isinstance(col, dict)), {})
        index_start = range_info.get("start", 0)
        index_step = range_info.get("step", 1)
        file_position = 0
        fields = ["row_index", *columns]

        for record_batch in parquet.iter_batches(
            batch_size=int(read_batch_size), columns=columns, use_pandas_metadata=True,
        ):
            frame = record_batch.to_pandas()
            if not has_index_field:
                start = index_start + file_position * index_step
                frame.index = pd.RangeIndex(start, start + len(frame) * index_step, index_step)
            for offset, row in enumerate(frame[columns].itertuples(index=True, name=None)):
                record = dict(zip(fields, row))
                record.update(path=resolved_path, file_position=file_position + offset)
                yield record
            file_position += len(frame)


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
        Rows from iter_spectra, in input order. Invalid spectra are recorded
        and skipped as whole rows; individual invalid peaks are not repaired.
    config : dict
        Configuration from fit_feature_config on the training set. Only the
        metadata vocabulary, scaling constants, quality settings, and peak cap
        are used. No structure keys or fingerprints enter the feature tensors.
    max_peaks : int or None, default None
        Keep at most this many peaks per spectrum. Higher intensity takes
        priority; ties at the cutoff favor the original peak order. Retained
        peaks are returned in ascending m/z order. None uses config['max_peaks'],
        which defaults to 127 and reserves one additional condition position.
    include_targets : bool or None, default None
        True requires a valid fingerprint on every retained row; False builds
        prediction inputs. None enables targets if any input row contains the
        fingerprint key. A missing or invalid target never becomes all zeros.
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
          config['metadata_features']. Quality
          features use the original peak count before the top-peak cap.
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
          categories, energy lists, or base-peak intensity use their documented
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
        "structure_keys": [row.get("canonicalized_inchikey14") for row in accepted],
        "df_issues": pd.DataFrame(issue_records, columns=_SPECTRUM_ISSUE_COLUMNS),
        "feature_config_signature": _spectrum_config_signature(config),
    }


def validate_spectra(
    path: str | Path | pd.DataFrame,
    config: dict,
    *,
    read_batch_size: int = 256,
    include_targets: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Audit a Parquet spectrum file and collect all row-level input issues.

    Parameters
    ----------
    path : str, pathlib.Path or pandas.DataFrame
        Parquet file accepted by iter_spectra, or an already loaded table.
        Peak arrays and fingerprints are checked in small batches. For a
        DataFrame, file_position means its zero-based positional row number.
    config : dict
        Configuration fitted on the training set with fit_feature_config.
    read_batch_size : int, default 256
        Maximum rows per Arrow read and per validation batch.
    include_targets : bool, default True
        Validate 2048-bit fingerprints as well as model inputs. Set to False
        for an unlabeled prediction file.

    Returns
    -------
    df_valid : pandas.DataFrame
        Lightweight index of usable spectra, in file order. Columns are
        file_position, row_index, and canonicalized_inchikey14. Spectra with
        warnings remain usable; spectra with row-level errors are excluded.
        No peak arrays, encoded tensors, or fingerprints are retained.
    df_issues : pandas.DataFrame
        All issues reported by collate_spectra, including warnings. Columns
        are path, file_position, row_index, canonicalized_inchikey14, field,
        issue_code, severity, action, and message, even when the table is
        empty. attrs contains n_rows, n_valid, and n_skipped counts.

        For file inputs, both tables store a source_file identity in attrs: resolved path,
        file size, and modification time in nanoseconds. Keep these attrs
        when passing df_valid to iter_spectra_batches.

    Raises
    ------
    ValueError
        If the configuration or read_batch_size is invalid, or the file
        changes during validation.
    KeyError
        If the Parquet schema is missing required input columns.

    Notes
    -----
    Row-level problems are collected without printing or interrupting the
    scan. File access, schema, and configuration errors still raise. Memory
    holds one encoded batch, the lightweight valid-row index, and the issue
    records. Run this audit once before training rather than every epoch.
    """
    if (
        isinstance(read_batch_size, bool)
        or not isinstance(read_batch_size, Integral)
        or read_batch_size < 1
    ):
        raise ValueError("read_batch_size must be a positive integer.")

    collate_spectra([], config, include_targets=include_targets)
    if isinstance(path, pd.DataFrame):
        positions, indices, keys, issue_frames = [], [], [], []
        for batch in iter_dataframe_batches(
            path, config, batch_size=read_batch_size, include_targets=include_targets,
        ):
            positions.extend(batch["file_positions"])
            indices.extend(batch["row_indices"])
            keys.extend(batch["structure_keys"])
            if not batch["df_issues"].empty:
                issue_frames.append(batch["df_issues"])
        df_valid = pd.DataFrame({
            "file_position": pd.Series(positions, dtype="int64"),
            "row_index": pd.Series(indices, dtype=object),
            "canonicalized_inchikey14": pd.Series(keys, dtype=object),
        })
        df_issues = pd.concat(issue_frames, ignore_index=True) if issue_frames else pd.DataFrame(columns=_SPECTRUM_ISSUE_COLUMNS)
        df_issues.attrs.update(n_rows=len(path), n_valid=len(df_valid), n_skipped=len(path) - len(df_valid))
        return df_valid, df_issues

    resolved_path = Path(path).resolve()
    before = resolved_path.stat()
    identity = {
        "path": str(resolved_path),
        "size": before.st_size,
        "mtime_ns": before.st_mtime_ns,
    }
    valid_positions, valid_indices, valid_keys = [], [], []
    issue_frames = []
    pending = []
    n_rows = 0
    spectra = iter_spectra(
        resolved_path, read_batch_size=read_batch_size,
        include_targets=include_targets,
    )
    try:
        for spectrum in spectra:
            n_rows += 1
            pending.append(spectrum)
            if len(pending) == read_batch_size:
                batch = collate_spectra(pending, config, include_targets=include_targets)
                valid_positions.extend(batch["file_positions"])
                valid_indices.extend(batch["row_indices"])
                valid_keys.extend(batch["structure_keys"])
                if not batch["df_issues"].empty:
                    issue_frames.append(batch["df_issues"])
                pending.clear()
        if pending:
            batch = collate_spectra(pending, config, include_targets=include_targets)
            valid_positions.extend(batch["file_positions"])
            valid_indices.extend(batch["row_indices"])
            valid_keys.extend(batch["structure_keys"])
            if not batch["df_issues"].empty:
                issue_frames.append(batch["df_issues"])
    finally:
        spectra.close()

    after = resolved_path.stat()
    if (after.st_size, after.st_mtime_ns) != (before.st_size, before.st_mtime_ns):
        raise ValueError("The spectrum file changed during validation; audit it again.")

    df_valid = pd.DataFrame({
        "file_position": pd.Series(valid_positions, dtype="int64"),
        "row_index": pd.Series(valid_indices, dtype=object),
        "canonicalized_inchikey14": pd.Series(valid_keys, dtype=object),
    })
    df_issues = (
        pd.concat(issue_frames, ignore_index=True)
        if issue_frames else pd.DataFrame(columns=_SPECTRUM_ISSUE_COLUMNS)
    )
    df_valid.attrs["source_file"] = identity.copy()
    df_issues.attrs.update(
        source_file=identity.copy(), n_rows=n_rows,
        n_valid=len(df_valid), n_skipped=n_rows - len(df_valid),
    )
    return df_valid, df_issues


def iter_dataframe_batches(
    df: pd.DataFrame,
    config: dict,
    *,
    batch_size: int = 32,
    include_targets: bool = True,
    sampling: str = "all",
    seed: int = 42,
    epoch: int = 0,
) -> Iterator[dict]:
    """Build checked batches directly from an already loaded spectrum table.

    Parameters
    ----------
    df : pandas.DataFrame
        Table with the same input fields as iter_spectra. Does not need a
        unique index. The table and its peak/label arrays are not modified.
    config : dict
        Feature configuration fitted on the training data.
    batch_size : int, default 32
        Maximum input rows per batch; invalid rows may reduce the output size.
    include_targets : bool, default True
        Require and validate the 2048-bit fingerprint column.
    sampling : {'all', 'structure'}, default 'all'
        'all' visits every row in order. 'structure' selects one row uniformly
        per canonicalized_inchikey14, then shuffles only the selected row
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
    This function is for a DataFrame already in memory. For large source
    files, use iter_spectra_batches on the Parquet path instead of loading
    the entire table merely to call this function. No random augmentation,
    instrument, source-library, or original-energy features are used.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")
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
        columns.append("canonicalized_inchikey14")
    missing = [column for column in columns if column not in df]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")
    columns.extend(name for name in ("base_peak_intensity", "canonicalized_inchikey14") if name in df and name not in columns)

    key_issues = []
    positions = range(len(df))
    if sampling == "structure":
        groups = {}
        for position, key in enumerate(df["canonicalized_inchikey14"]):
            if not isinstance(key, str) or not key.strip():
                key_issues.append(_spectrum_issue(
                    {"file_position": position, "row_index": df.index[position],
                     "canonicalized_inchikey14": None},
                    "canonicalized_inchikey14", "Structure sampling requires a nonempty string key.",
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


def _cache_spectrum_for_shuffle(spectrum: dict) -> tuple[dict, bool]:
    """Detach one selected row and losslessly pack its valid binary target."""
    cached, packed_target = {}, False
    for name, value in spectrum.items():
        if name == "fingerprint":
            try:
                target = np.asarray(value)
            except (TypeError, ValueError):
                target = None
            if (
                target is not None and target.shape == (2048,)
                and target.dtype.kind in "buif"
                and ((target == 0) | (target == 1)).all()
            ):
                cached[name] = np.packbits(target.astype(np.uint8, copy=False))
                packed_target = True
                continue
        # Retaining an Arrow-backed NumPy view would pin the entire read
        # batch. Invalid targets keep their original values for collate's
        # issue collection; casting or packing them could conceal errors.
        cached[name] = value.copy() if isinstance(value, np.ndarray) else value
    return cached, packed_target


def iter_spectra_batches(
    path: str | Path,
    config: dict,
    *,
    batch_size: int = 32,
    read_batch_size: int = 256,
    include_targets: bool = True,
    df_index: pd.DataFrame | None = None,
    sampling: str = "all",
    seed: int = 42,
    epoch: int = 0,
    shuffle_buffer_size: int | None = None,
    show_progress: bool = False,
) -> Iterator[dict]:
    """Build checked batches with global shuffling for structure sampling.

    Parameters
    ----------
    path : str or pathlib.Path
        Parquet spectrum file accepted by iter_spectra.
    config : dict
        Configuration fitted on the training set with fit_feature_config.
    batch_size : int, default 32
        Maximum sampled input rows per model batch. A batch may contain fewer
        usable rows when validation excludes a spectrum, or at end of file.
    read_batch_size : int, default 256
        Maximum rows per Arrow read, independent of model batch_size.
    include_targets : bool, default True
        Read and validate fingerprints. Set to False for unlabeled inference.
    df_index : pandas.DataFrame or None, default None
        Optional lightweight row index returned by validate_spectra. Its
        file_position column must contain unique integer positions in this
        file. The stored source_file identity is checked when present.
        Structure sampling also requires canonicalized_inchikey14 values
        that are nonempty strings. No peak arrays or labels are needed here.
    sampling : {'all', 'structure'}, default 'all'
        'all' returns every selected row in file order. Without df_index,
        every file row is selected. 'structure' requires df_index and chooses
        one spectrum uniformly within each structure for this epoch. Every
        indexed structure appears once before row-level validation, so no
        model batch contains two spectra from the same indexed structure.
        All selected spectra are cached, then globally shuffled before any
        model batch is yielded, regardless of their order in the file.
    seed : int, default 42
        Nonnegative seed used only for structure sampling and global shuffle.
    epoch : int, default 0
        Nonnegative epoch number. Increment it each epoch to change the
        reproducible spectrum selection and shuffle without changing the
        global NumPy random state.
    shuffle_buffer_size : int or None, default None
        Deprecated compatibility argument. A positive integer is accepted but
        ignored: structure sampling always uses a global shuffle. It no
        longer limits memory or changes the order. 'all' never shuffles.
    show_progress : bool, default False
        Display a tqdm bar while caching the selected spectra for this epoch.
        No cache or cache progress bar is used for sampling='all'.

    Yields
    ------
    batch : dict
        The dictionary returned by collate_spectra, including tensors,
        row_indices, file_positions, structure_keys, and df_issues. A batch
        whose rows are all invalid is still yielded with zero valid spectra
        so its issue records are not lost. Inspect the batch size before
        sending it to a model. The final partial batch is also yielded.

    Raises
    ------
    TypeError
        If df_index is not a DataFrame when supplied.
    ValueError
        If sizes, sampling, seed, epoch, row positions, structure keys, or a
        saved file identity are invalid or inconsistent with the input file.
    KeyError
        If df_index or the Parquet schema lacks a required column.

    Notes
    -----
    Structure sampling scans Parquet once in read_batch_size chunks, caching
    only this epoch's selected spectra in CPU memory. The first model batch
    follows completion of this scan. Valid binary targets occupy 256 bytes
    each while cached and are restored to 2048 values when batching. Peak
    arrays are unchanged. Cache entries are released as they are consumed;
    nothing is saved to disk. Memory scales with the number and lengths of
    selected spectra, not a fixed shuffle buffer. Read-batch size does not
    affect selection or shuffle order. 'all' remains a streaming reader.
    Exhaust or explicitly close this generator to release files and cache.
    """
    import pyarrow.parquet as pq

    for name, value in (
        ("batch_size", batch_size), ("read_batch_size", read_batch_size),
    ):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    if shuffle_buffer_size is not None and (
        isinstance(shuffle_buffer_size, bool)
        or not isinstance(shuffle_buffer_size, Integral) or shuffle_buffer_size < 1
    ):
        raise ValueError("shuffle_buffer_size must be a positive integer or None.")
    if not isinstance(show_progress, bool):
        raise TypeError("show_progress must be a boolean.")
    for name, value in (("seed", seed), ("epoch", epoch)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer.")
    if sampling not in ("all", "structure"):
        raise ValueError("sampling must be 'all' or 'structure'.")
    if df_index is not None and not isinstance(df_index, pd.DataFrame):
        raise TypeError("df_index must be a pandas DataFrame or None.")
    if sampling == "structure" and df_index is None:
        raise ValueError("Structure sampling requires df_index from validate_spectra.")

    collate_spectra([], config, include_targets=include_targets)
    resolved_path = Path(path).resolve()
    file_stat = resolved_path.stat()
    with pq.ParquetFile(resolved_path) as parquet:
        n_file_rows = parquet.metadata.num_rows

    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(epoch)]))
    selected_positions = None
    if df_index is not None:
        required = ["file_position"]
        if sampling == "structure":
            required.append("canonicalized_inchikey14")
        missing = [name for name in required if name not in df_index.columns]
        if missing:
            raise KeyError(f"Missing row-index columns: {missing}")
        saved_identity = df_index.attrs.get("source_file")
        if saved_identity is not None:
            if (
                not isinstance(saved_identity, dict)
                or not isinstance(saved_identity.get("path"), str)
                or Path(saved_identity["path"]) != resolved_path
                or saved_identity.get("size") != file_stat.st_size
                or saved_identity.get("mtime_ns") != file_stat.st_mtime_ns
            ):
                raise ValueError("df_index does not identify the current spectrum file.")

        positions = df_index["file_position"].tolist()
        if any(
            isinstance(position, bool) or not isinstance(position, Integral)
            or position < 0 or position >= n_file_rows
            for position in positions
        ):
            raise ValueError("file_position values must be integers within the file's row range.")
        if len(set(positions)) != len(positions):
            raise ValueError("df_index contains duplicate file_position values.")

        if sampling == "structure":
            keys = df_index["canonicalized_inchikey14"]
            if any(not isinstance(key, str) or not key.strip() for key in keys):
                raise ValueError("Structure sampling requires nonempty string structure keys.")
            selected_positions = set()
            groups = df_index.groupby("canonicalized_inchikey14", sort=True)["file_position"]
            for _, group in groups:
                group_positions = np.sort(group.to_numpy(dtype=np.int64))
                selected_positions.add(int(group_positions[rng.integers(len(group_positions))]))
        else:
            selected_positions = set(positions)
        if not selected_positions:
            return

    spectra = iter_spectra(
        resolved_path, read_batch_size=read_batch_size,
        include_targets=include_targets,
    )
    pending, selected_cache = [], []
    try:
        if sampling == "structure":
            # A bounded local shuffle cannot mix sources stored in large
            # contiguous blocks. Retain this epoch's selected rows first,
            # then permute the complete selection before yielding a batch.
            with tqdm(
                total=len(selected_positions), desc=f"Cache epoch {epoch + 1}",
                unit="spectrum", disable=not show_progress, leave=False,
                dynamic_ncols=True, mininterval=0.5,
            ) as progress:
                try:
                    for spectrum in spectra:
                        if spectrum["file_position"] not in selected_positions:
                            continue
                        selected_positions.remove(spectrum["file_position"])
                        selected_cache.append(_cache_spectrum_for_shuffle(spectrum))
                        progress.update(1)
                        if not selected_positions:
                            break
                    if selected_positions:
                        raise ValueError("Some selected file positions were not read from Parquet.")
                finally:
                    spectra.close()

            # The cache was filled in file order. Its global permutation is
            # independent of Arrow read sizes and the obsolete buffer limit.
            for cache_position in rng.permutation(len(selected_cache)):
                spectrum, packed_target = selected_cache[int(cache_position)]
                selected_cache[int(cache_position)] = None
                if packed_target:
                    spectrum["fingerprint"] = np.unpackbits(spectrum["fingerprint"])
                pending.append(spectrum)
                if len(pending) == batch_size:
                    yield collate_spectra(pending, config, include_targets=include_targets)
                    pending.clear()
            if pending:
                yield collate_spectra(pending, config, include_targets=include_targets)
            return

        for spectrum in spectra:
            if selected_positions is not None:
                if spectrum["file_position"] not in selected_positions:
                    continue
                selected_positions.remove(spectrum["file_position"])

            pending.append(spectrum)
            if len(pending) == batch_size:
                yield collate_spectra(pending, config, include_targets=include_targets)
                pending.clear()
            if selected_positions is not None and not selected_positions:
                break

        if pending:
            yield collate_spectra(pending, config, include_targets=include_targets)
    finally:
        spectra.close()
        selected_cache.clear()
        pending.clear()
