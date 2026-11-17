import pandas as pd
import numpy as np

from collections.abc import Iterator, Sequence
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


def _feature_bin_count(bin_width: float, max_mz: float) -> int:
    """Validate the m/z grid used by both fitting and transformation."""
    for name, value in (("bin_width", bin_width), ("max_mz", max_mz)):
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{name} must be a real number.")
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive.")

    width, upper = float(bin_width), float(max_mz)
    if width < 1e-12:
        raise ValueError("bin_width is too small for 12-decimal bin boundaries.")
    ratio = upper / width
    if not np.isfinite(ratio):
        raise ValueError("The requested number of bins is not finite.")
    count = round(ratio)
    # Bound the tolerance relative to the bin width for very small grids.
    if count < 1 or abs(count * width - upper) > min(1e-9, width * 1e-8):
        raise ValueError("max_mz must be an integer multiple of bin_width.")
    return count


def _validate_spectrum_metadata_config(config: dict) -> dict:
    """Validate the fitted metadata vocabulary and scales and return the adduct map."""
    if not isinstance(config, dict):
        raise TypeError("config must be a dictionary returned by fit_feature_config.")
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

    for name in ("precursor_scale", "energy_scale", "energy_count_scale"):
        value = config[name]
        if (
            isinstance(value, bool) or not isinstance(value, Real)
            or not np.isfinite(value) or value <= 0
        ):
            raise ValueError(f"{name} must be a finite positive real number.")
    return adduct_map


def _read_spectrum_peaks(mzs, intensities, precursor_mz) -> tuple[np.ndarray, np.ndarray, float]:
    """Read and validate a paired fragment spectrum and its precursor m/z."""
    mz = np.asarray(mzs, dtype=np.float64)
    intensity = np.asarray(intensities, dtype=np.float64)
    precursor = float(precursor_mz)

    if mz.ndim != 1 or intensity.shape != mz.shape or not mz.size:
        raise ValueError("Peak arrays must be nonempty, 1-D, and equally long.")
    if not np.isfinite(mz).all() or (mz <= 0).any():
        raise ValueError("Fragment m/z values must be finite and positive.")
    if (
        not np.isfinite(intensity).all()
        or (intensity < 0).any()
        or (intensity > 1 + 1e-6).any()
    ):
        raise ValueError("Normalized intensities must be finite and in [0, 1].")
    if not np.isfinite(precursor) or precursor <= 0:
        raise ValueError("precursor_mz must be finite and positive.")
    return mz, intensity, precursor


def _encode_spectrum_metadata(
    out: np.ndarray, precursor: float, adduct, ion_mode, raw_energy, config: dict
) -> None:
    """Write scaled precursor, adduct, ion mode, and eV features to a zeroed row."""
    adduct_map = config["adduct_to_id"]
    mode_start = 1 + len(adduct_map) + 1
    adduct_name = "" if pd.isna(adduct) else str(adduct).strip()
    mode_name = "" if pd.isna(ion_mode) else str(ion_mode).strip().lower()
    out[0] = precursor / config["precursor_scale"]
    out[1 + adduct_map.get(adduct_name, 0)] = 1
    out[mode_start + {"positive": 1, "negative": 2}.get(mode_name, 0)] = 1

    if pd.api.types.is_scalar(raw_energy) and pd.isna(raw_energy):
        energy = np.empty(0, dtype=np.float64)
    else:
        energy = np.asarray(raw_energy, dtype=np.float64)
    if energy.ndim != 1 or not np.isfinite(energy).all() or (energy < 0).any():
        raise ValueError("Energy must be a finite nonnegative 1-D sequence in eV.")
    if energy.size:
        out[-5:] = (
            energy.mean() / config["energy_scale"],
            energy.min() / config["energy_scale"],
            energy.max() / config["energy_scale"],
            energy.size / config["energy_count_scale"],
            0,
        )
    else:
        out[-1] = 1


def fit_feature_config(
    df_train: pd.DataFrame,
    bin_width: float = 0.2,
    max_mz: float = 2000.0,
) -> dict:
    """Configure spectrum features and build the adduct vocabulary from training rows.

    Parameters
    ----------
    df_train : pandas.DataFrame
        Nonempty training table with an 'adduct' column of scalar labels.
        Nonmissing labels are converted to text and stripped of surrounding
        whitespace. Only distinct nonempty labels enter the vocabulary.
    bin_width : float, default 0.2
        Width in m/z units of both the fragment and difference bins.
        The minimum width is 1e-12, the resolution of the rounded edges.
    max_mz : float, default 2000.0
        Exclusive upper bound of both channels. Must be a positive integer
        multiple of bin_width (within floating-point tolerance).

    Returns
    -------
    config : dict
        JSON-serializable settings for transform_spectra_batch. 'bin_width',
        'max_mz', and 'n_bins' define each channel. 'adduct_to_id' maps
        sorted, case-sensitive training labels to IDs starting at 1.
        ID 0 is reserved for missing or unseen labels, including when the
        entire training column is missing. 'precursor_scale', 'energy_scale',
        and 'energy_count_scale' default to 2000, 100, and 10 respectively.
        'input_dim' equals 2 * n_bins + len(adduct_to_id) + 10.

    Raises
    ------
    KeyError
        If 'adduct' is missing.
    TypeError
        If bin_width or max_mz is not a real number or is a boolean.
    ValueError
        If the training table is empty or the requested grid is invalid.

    Notes
    -----
    Only the adduct vocabulary is learned from the data. Scaling constants
    are fixed, including when max_mz changes. Save the returned configuration
    with the model and reuse it for validation, local testing, and inference.
    """
    if "adduct" not in df_train:
        raise KeyError("Missing required columns: ['adduct']")
    if df_train.empty:
        raise ValueError("Cannot fit feature configuration on an empty training table.")

    n_bins = _feature_bin_count(bin_width, max_mz)
    labels = df_train["adduct"].dropna().astype(str).str.strip()
    names = sorted(set(labels) - {""})
    adduct_to_id = {name: i for i, name in enumerate(names, start=1)}

    return {
        "bin_width": float(bin_width),
        "max_mz": float(max_mz),
        "n_bins": n_bins,
        "adduct_to_id": adduct_to_id,
        "precursor_scale": 2000.0,
        "energy_scale": 100.0,
        "energy_count_scale": 10.0,
        "input_dim": 2 * n_bins + len(adduct_to_id) + 10,
    }


def transform_spectra_batch(df_batch: pd.DataFrame, config: dict) -> np.ndarray:
    """Encode a batch of MS/MS spectra using a fitted feature configuration.

    Parameters
    ----------
    df_batch : pandas.DataFrame
        One spectrum per row. Requires 'ms2_mzs' and
        'ms2_normalized_intensities' (paired, nonempty, finite 1-D arrays),
        'precursor_mz' (finite and positive), 'adduct', 'ionization_mode',
        and 'collision_energy_ev'. Fragment m/z must be positive and
        intensities must be in [0, 1], allowing 1e-6 above 1 for rounding.
        At least one positive-intensity fragment must fall below max_mz.
        Energy is a 1-D sequence of finite nonnegative values in eV.
        An empty sequence or missing scalar represents unknown energy.
    config : dict
        Configuration returned by fit_feature_config on the training set,
        optionally reloaded from JSON. Use the same vocabulary, grid, and
        scaling constants for every batch passed to a given model.

    Returns
    -------
    X : numpy.ndarray
        Dense float32 matrix of shape (len(df_batch), config['input_dim']).
        Columns appear in this order:

        * n_bins fragment m/z bins, then n_bins precursor-minus-fragment bins.
        * One precursor m/z value divided by precursor_scale.
        * Adduct one-hot values in ID order, starting with the unknown slot.
        * Three ion-mode slots: unknown, positive, negative. Mode names are
          stripped and matched case-insensitively.
        * Five energy values: mean, minimum, maximum (each divided by
          energy_scale), count divided by energy_count_scale, and a missing
          flag. Missing energy gives [0, 0, 0, 0, 1].

        Rows follow the input order, including duplicate index labels.
        An empty batch with the required columns returns a zero-row matrix.

    Raises
    ------
    KeyError
        If a required column or configuration key is missing.
    TypeError
        If config is not a dictionary.
    ValueError
        If configuration values are inconsistent, the output matrix would
        exceed 256 MiB, or a spectrum cannot be encoded. Spectrum errors
        include the original row index label.

    Notes
    -----
    Weights are sqrt(intensity / maximum intensity of the entire spectrum),
    including peaks outside the grid. Each channel independently keeps
    values in [0, max_mz) and takes the maximum weight per bin. Bin lookup
    rounds values and edges to 12 decimal places. Mass differences of zero
    enter the first bin. Normalized metadata are not clipped to [0, 1].
    Neither the input table nor the configuration is modified.
    """
    columns = list(_SPECTRUM_INPUT_COLUMNS)
    missing = [name for name in columns if name not in df_batch.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")
    if not isinstance(config, dict):
        raise TypeError("config must be a dictionary returned by fit_feature_config.")

    width = config["bin_width"]
    upper = config["max_mz"]
    try:
        n_bins = _feature_bin_count(width, upper)
    except TypeError as exc:
        raise ValueError(f"Invalid bin configuration: {exc}") from exc
    stored_count = config["n_bins"]
    if (
        isinstance(stored_count, bool)
        or not isinstance(stored_count, Integral)
        or stored_count != n_bins
    ):
        raise ValueError("n_bins must agree with bin_width and max_mz.")

    adduct_map = _validate_spectrum_metadata_config(config)
    precursor_pos = 2 * n_bins
    expected_dim = precursor_pos + 1 + (len(adduct_map) + 1) + 3 + 5
    input_dim = config["input_dim"]
    if (
        isinstance(input_dim, bool) or not isinstance(input_dim, Integral)
        or input_dim != expected_dim
    ):
        raise ValueError("input_dim must agree with the bin and category configuration.")

    required_bytes = len(df_batch) * expected_dim * np.dtype(np.float32).itemsize
    if required_bytes > 256 * 1024**2:
        raise ValueError(
            f"Output matrix requires {required_bytes / 1024**2:.1f} MiB. "
            "Reduce the batch size to stay within 256 MiB."
        )
    X = np.zeros((len(df_batch), expected_dim), dtype=np.float32)
    if df_batch.empty:
        return X

    with np.errstate(over="ignore"):
        edges = np.round(np.arange(n_bins + 1) * float(width), 12)
    if not np.isfinite(edges).all() or not (np.diff(edges) > 0).all():
        raise ValueError("The rounded bin edges must be finite and strictly increasing.")

    # Report conversion and floating-point errors at the originating spectrum.
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for i, row in enumerate(df_batch[columns].itertuples()):
            try:
                mz, intensity, precursor = _read_spectrum_peaks(
                    row.ms2_mzs, row.ms2_normalized_intensities, row.precursor_mz
                )
                if not ((mz < upper) & (intensity > 0)).any():
                    raise ValueError("No positive-intensity fragment in the binning range.")

                weights = np.sqrt(intensity / intensity.max())
                for values, offset in ((mz, 0), (precursor - mz, n_bins)):
                    keep = (values >= 0) & (values < upper)
                    rounded = np.round(values[keep], 12)
                    bins = np.searchsorted(edges, rounded, side="right") - 1
                    # A value just below the upper bound can round up to its edge.
                    bins = np.minimum(bins, n_bins - 1)
                    np.maximum.at(X[i, offset:offset + n_bins], bins, weights[keep])

                _encode_spectrum_metadata(
                    X[i, precursor_pos:], precursor, row.adduct, row.ionization_mode,
                    row.collision_energy_ev, config,
                )

                if not np.isfinite(X[i]).all():
                    raise ValueError("Encoded features contain a nonfinite value.")
            except (TypeError, ValueError, FloatingPointError, OverflowError) as exc:
                raise ValueError(f"Spectrum at index {row.Index!r}: {exc}") from exc

    return X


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
        zero-based file position if the file has no stored index.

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

    columns = list(_SPECTRUM_INPUT_COLUMNS)
    if include_targets:
        columns.append("fingerprint")

    with pq.ParquetFile(path) as parquet:
        schema = parquet.schema_arrow
        missing = [name for name in columns if name not in schema.names]
        if missing:
            raise KeyError(f"Missing required columns: {missing}")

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
            file_position += len(frame)

            for row in frame[columns].itertuples(index=True, name=None):
                yield dict(zip(fields, row))


def collate_spectra(
    spectra: Sequence[dict],
    config: dict,
    *,
    max_peaks: int = 128,
) -> dict:
    """Pad variable-length peak lists and build a Transformer batch on CPU.

    Parameters
    ----------
    spectra : sequence of dict
        One nonempty model batch of rows from iter_spectra, in input order.
        Supply fingerprints for all rows or omit them from all rows.
    config : dict
        Configuration from fit_feature_config on the training set. Only the
        adduct vocabulary and the three metadata scaling constants are used.
    max_peaks : int, default 128
        Keep at most this many peaks per spectrum. Higher intensity takes
        priority; ties at the cutoff favor the original peak order. Retained
        peaks are returned in ascending m/z order.

    Returns
    -------
    batch : dict
        CPU tensors with B spectra and L retained peaks in the longest row:

        * peaks: float32 (B, L, 3). Each peak contains fragment m/z,
          sqrt(intensity / full-spectrum maximum), and signed precursor m/z
          minus fragment m/z. Padded peaks contain zeros.
        * metadata: float32 (B, K + 10), where K is the number of known
          adducts. Columns match the metadata tail of transform_spectra_batch:
          scaled precursor m/z, adduct and mode one-hots, and five eV
          features (mean, min, max, count, missing flag).
        * padding_mask: bool (B, L + 1). The leading False reserves a
          precursor token for the model. True marks a padded fragment.
        * targets: float32 (B, 2048) containing binary Morgan fingerprints,
          or None for an unlabeled batch.

    Raises
    ------
    ValueError
        If the batch is empty, max_peaks is invalid, or a row contains
        invalid peaks, metadata, or a malformed or inconsistent target.
        Row errors include row_index when available.
    """
    import torch

    if len(spectra) == 0:
        raise ValueError("Cannot collate an empty batch.")
    if isinstance(max_peaks, bool) or not isinstance(max_peaks, Integral) or max_peaks < 1:
        raise ValueError("max_peaks must be a positive integer.")

    adduct_map = _validate_spectrum_metadata_config(config)
    batch_size = len(spectra)
    metadata = np.zeros((batch_size, len(adduct_map) + 10), dtype=np.float32)
    has_targets = "fingerprint" in spectra[0]
    targets = np.empty((batch_size, 2048), dtype=np.float32) if has_targets else None
    peak_lists = []

    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for i, row in enumerate(spectra):
            try:
                mz, intensity, precursor = _read_spectrum_peaks(
                    row["ms2_mzs"], row["ms2_normalized_intensities"], row["precursor_mz"],
                )
                maximum = intensity.max()
                if maximum <= 0:
                    raise ValueError("Expected at least one positive-intensity peak.")

                # Use one set of indices for m/z, intensity and mass difference.
                if len(mz) > max_peaks:
                    strongest = np.argsort(-intensity, kind="stable")[:max_peaks]
                    keep = np.sort(strongest)
                    mz, intensity = mz[keep], intensity[keep]
                order = np.argsort(mz, kind="stable")
                mz = mz[order]
                peak_lists.append(np.column_stack((
                    mz, np.sqrt(intensity[order] / maximum), precursor - mz,
                )).astype(np.float32))

                _encode_spectrum_metadata(
                    metadata[i], precursor, row["adduct"], row["ionization_mode"],
                    row["collision_energy_ev"], config,
                )
                if ("fingerprint" in row) != has_targets:
                    raise ValueError("Cannot mix labeled and unlabeled spectra in one batch.")
                if has_targets:
                    fp = np.asarray(row["fingerprint"])
                    if (
                        fp.shape != (2048,) or fp.dtype.kind not in "buif"
                        or not ((fp == 0) | (fp == 1)).all()
                    ):
                        raise ValueError("fingerprint must contain exactly 2048 binary values.")
                    targets[i] = fp
            except (KeyError, TypeError, ValueError, FloatingPointError, OverflowError) as exc:
                raise ValueError(f"Spectrum at index {row.get('row_index', i)!r}: {exc}") from exc

    # Prepend only the mask slot; the model constructs the precursor token.
    length = max(map(len, peak_lists))
    peaks = np.zeros((batch_size, length, 3), dtype=np.float32)
    padding_mask = np.ones((batch_size, length + 1), dtype=bool)
    for i, spectrum_peaks in enumerate(peak_lists):
        count = len(spectrum_peaks)
        peaks[i, :count] = spectrum_peaks
        padding_mask[i, :count + 1] = False

    return {
        "peaks": torch.from_numpy(peaks),
        "metadata": torch.from_numpy(metadata),
        "padding_mask": torch.from_numpy(padding_mask),
        "targets": torch.from_numpy(targets) if has_targets else None,
    }
