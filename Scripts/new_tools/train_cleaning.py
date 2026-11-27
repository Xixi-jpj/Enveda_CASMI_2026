"""Prepare SMILES-cleaned spectrum rows for training and audit exclusions."""

from collections import Counter
from decimal import Decimal, InvalidOperation
from functools import lru_cache
from numbers import Integral, Real
import re

import numpy as np
import pandas as pd
from rdkit import Chem, rdBase
from tqdm.auto import tqdm


__all__ = ["clean_training_spectra"]

_TEST_ADDUCTS = (
    "[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Na]+",
    "[M+K]+", "[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+Cl]-",
)
_ELECTRON_MASS_DA = 0.000548579909065
_MISSING_TEXT = frozenset({"", "none", "null", "nan", "na", "n/a", "unknown", "-", "<na>"})
_SIGN_TRANSLATION = str.maketrans({
    "\u2212": "-", "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-",
    "\u2014": "-", "\ufe63": "-", "\uff0d": "-", "\uff0b": "+",
})
_ADDUCT_PATTERN = re.compile(
    r"\[(?P<m>[1-9][0-9]*)?M(?P<terms>(?:[+-][A-Za-z0-9]+)*)\](?P<z>[1-9][0-9]*)?(?P<sign>[+-])"
)
_ATOM_PATTERN = re.compile(r"([A-Z][a-z]?)([1-9][0-9]*)?")
_ISSUE_COLUMNS = ("row_position", "row_index", "ingest_lib", "action", "actions", "steps", "issue_types", "events")


def _is_missing(value):
    """Recognize scalar missing values and conventional empty metadata text."""
    if isinstance(value, str):
        return value.strip().lower() in _MISSING_TEXT
    return bool(pd.api.types.is_scalar(value) and pd.isna(value))


def _text(value):
    return "" if _is_missing(value) else str(value).strip()


def _object_array(values):
    """Keep None and list/array cells without pandas converting None to NaN."""
    result = np.empty(len(values), dtype=object)
    for index, value in enumerate(values):
        result[index] = value
    return result


@lru_cache(maxsize=1)
def _atomic_masses():
    table = Chem.GetPeriodicTable()
    return {table.GetElementSymbol(i): table.GetMostCommonIsotopeMass(i) for i in range(1, 119)}


@lru_cache(maxsize=4096)
def _parse_adduct(value):
    """Parse explicit composition, molecule multiplicity and signed charge."""
    if not isinstance(value, str) or _is_missing(value):
        raise ValueError("Adduct must be a nonempty string.")
    text = re.sub(r"\s+", "", value.translate(_SIGN_TRANSLATION))
    match = _ADDUCT_PATTERN.fullmatch(text)
    if match is None:
        raise ValueError(f"Cannot safely interpret adduct {value!r}.")
    multiplicity = int(match["m"] or 1)
    charge = int(match["z"] or 1) * (1 if match["sign"] == "+" else -1)
    changes = Counter()
    for sign, term in re.findall(r"([+-])([A-Za-z0-9]+)", match["terms"]):
        parsed = re.fullmatch(r"([1-9][0-9]*)?([A-Za-z][A-Za-z0-9]*)", term)
        if parsed is None or parsed[2] == "Ac":
            raise ValueError(f"Ambiguous adduct term {term!r}.")
        coefficient = int(parsed[1] or 1) * (1 if sign == "+" else -1)
        position = 0
        for atom in _ATOM_PATTERN.finditer(parsed[2]):
            if atom.start() != position or atom[1] not in _atomic_masses():
                raise ValueError(f"Unsupported adduct formula {parsed[2]!r}.")
            changes[atom[1]] += coefficient * int(atom[2] or 1)
            position = atom.end()
        if not position or position != len(parsed[2]):
            raise ValueError(f"Unsupported adduct formula {parsed[2]!r}.")
    return multiplicity, charge, tuple(sorted((element, count) for element, count in changes.items() if count))


@lru_cache(maxsize=1)
def _adduct_spellings():
    return {_parse_adduct(adduct): adduct for adduct in _TEST_ADDUCTS}


def _positive_number(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite positive number.")
    number = float(value)
    if not np.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be a finite positive number.")
    return number


def _theoretical_mz(mass, signature):
    """Calculate ion m/z from neutral mass, atom changes and electron mass."""
    multiplicity, charge, changes = signature
    shift = sum(_atomic_masses()[element] * count for element, count in changes)
    value = (multiplicity * mass + shift - charge * _ELECTRON_MASS_DA) / abs(charge)
    return _positive_number(value, "theoretical precursor m/z")


def _precursor_rounding_bounds(observed, decimals):
    """Return half-open round-half-up bounds only for values on the chosen grid.

    Decimal arithmetic checks the stored value, not its formatted display.
    None disables the fallback. For positive m/z and two decimal places,
    303.09 represents [303.085, 303.095); 303.091 is not eligible.
    """
    if decimals is None:
        return None
    value = Decimal(str(observed))
    quantum = Decimal(1).scaleb(-decimals)
    try:
        if value != value.quantize(quantum):
            return None
    except InvalidOperation:
        # Extreme finite inputs cannot use the rounding fallback.
        return None
    half_step = quantum / 2
    return value - half_step, value + half_step


def _read_peak_arrays(mzs, intensities):
    """Validate array layout; individual nonfinite values are handled separately."""
    mz = np.asarray(mzs)
    intensity = np.asarray(intensities)
    if mz.ndim != 1 or intensity.ndim != 1 or mz.size != intensity.size:
        raise ValueError("Peak arrays must be one-dimensional and have equal lengths.")
    for array in (mz, intensity):
        if array.dtype.kind == "O":
            if any(not (_is_missing(value) or (isinstance(value, Real) and not isinstance(value, (bool, np.bool_))))
                   for value in array):
                raise ValueError("Peak arrays contain nonnumeric values.")
        elif array.dtype.kind not in "fiu":
            raise ValueError("Peak arrays must contain real numeric values.")
    if mz.dtype.kind == "O":
        mz = np.asarray([np.nan if _is_missing(value) else value for value in mz], dtype=np.float64)
    if intensity.dtype.kind == "O":
        intensity = np.asarray([np.nan if _is_missing(value) else value for value in intensity], dtype=np.float64)
    return mz.astype(np.float64, copy=False), intensity.astype(np.float64, copy=False)


def _filter_peaks(mz, intensity, precursor_mz, precursor_margin_da, relative_intensity_threshold, max_peaks):
    """Cap, remove nonpositive intensities, merge exact m/z duplicates and normalize."""
    counters = {"input_peaks": len(mz)}
    keep = mz <= precursor_mz + precursor_margin_da
    counters["above_precursor_cap"] = int((~keep).sum())
    mz, intensity = mz[keep], intensity[keep]
    keep = intensity > 0
    counters["nonpositive_intensity"] = int((~keep).sum())
    mz, intensity = mz[keep], intensity[keep]
    unique, inverse = np.unique(mz, return_inverse=True)
    maxima = np.zeros(len(unique), dtype=np.float64)
    np.maximum.at(maxima, inverse, intensity)
    counters["duplicate_peaks"] = len(mz) - len(unique)
    mz, intensity = unique, maxima
    keep = intensity >= intensity.max() * relative_intensity_threshold if len(intensity) else np.zeros(0, dtype=bool)
    counters["below_relative_threshold"] = int((~keep).sum())
    mz, intensity = mz[keep], intensity[keep]
    order = np.lexsort((mz, -intensity))
    counters["above_peak_limit"] = max(0, len(order) - max_peaks)
    selected = order[:max_peaks]
    mz, intensity = mz[selected], intensity[selected]
    if len(intensity):
        intensity = intensity / intensity.max()
    counters["output_peaks"] = len(mz)
    return mz, intensity, counters


def _instrument_family(instrument):
    """Recognize analyzer families; this alone does not prove source or activation."""
    name = _text(instrument).upper()
    compact = re.sub(r"[^A-Z0-9]", "", name)
    # Infusion describes sample introduction; it is not a Fusion analyzer.
    fusion_model = bool(re.search(r"(?<![A-Z0-9])FUSION(?![A-Z0-9])", name)) or "ORBITRAPFUSION" in compact
    if "ZENOTOF" in compact or "7600" in compact:
        return "ead_capable"
    if "TIMSTOF" in compact:
        return "timstof"
    if fusion_model or any(token in compact for token in ("LUMOS", "IDX")) or ("LTQ" in compact and "ORBITRAP" in compact):
        return "hybrid_collision"
    if any(token in compact for token in ("QITFT", "ITFT")):
        return "itft"
    if "ITTOF" in compact:
        return "ittof"
    if any(token in compact for token in ("QEXACTIVE", "QEHF", "EXPLORIS")):
        return "q_exactive"
    if "QFT" in compact or "QORBITRAP" in compact:
        return "qft"
    if "ORBITRAP" in compact:
        return "orbitrap"
    if "HYBRIDFT" in compact:
        return "hybrid_ft"
    if any(token in compact for token in ("QTOF", "MAXIS", "IMPACTHD", "SYNAPT")):
        return "qtof"
    if any(token in compact for token in ("QQ", "QUATTRO", "TRIPLEQUAD")):
        return "triple_quad"
    if any(token in compact for token in ("IONTRAP", "LTQ", "QIT")) or compact in {
        "IT", "LIT", "ESIIT", "LCESIIT", "ESILIT", "LCESILIT",
    }:
        return "ion_trap"
    if "TOF" in compact:
        return "tof"
    if compact.endswith("FT") or "FTICR" in compact:
        return "ft"
    if "HRMS" in compact:
        return "hrms"
    if compact in {"Q", "ESIQ", "LCESIQ"}:
        return "single_quad"
    return "unknown"


def _metadata_evidence(instrument, energy_original, energy_units):
    """Read explicit method labels without converting raw energy strings."""
    text = " | ".join(_text(value).upper() for value in (instrument, energy_original, energy_units))
    compact = re.sub(r"[^A-Z0-9]", "", text)
    forbidden_sources = [name for name in ("MALDI", "FAB", "APCI", "APPI", "DART", "DESI") if name in compact]
    if re.search(r"(?<![A-Z])EI(?![A-Z])", text) or "GCEI" in compact:
        forbidden_sources.append("EI")
    if re.search(r"(?<![A-Z])(?:CI|FD|LDI)(?![A-Z])", text):
        forbidden_sources.append("other_non_esi")
    if re.search(r"\b(?:IN[\s_-]*SOURCE|ION[\s_-]*SOURCE)\b", text) or "INSOURCECID" in compact:
        forbidden_sources.append("in_source")
    excluded_methods = [name for name in ("EAD", "ECD", "ETD", "UVPD", "EThcD", "ETciD", "IRMPD", "SID")
                        if re.search(rf"(?<![A-Z]){name.upper()}(?![A-Z])", text)]
    # Recognize attached numeric values such as 35HCD without matching HCD as CID.
    hcd = bool(re.search(r"(?<![A-Z])HCD(?![A-Z])", text))
    cid = bool(re.search(r"(?<![A-Z])CID(?![A-Z])", text))
    esi = bool(re.search(r"(?<![A-Z])(?:NANO|H)?ESI(?![A-Z])", text)) or "ELECTROSPRAY" in compact
    sori = bool(re.search(r"\bSORI[\s_-]*CID\b", text))
    return {
        "explicit_esi": esi, "forbidden_sources": tuple(forbidden_sources),
        "excluded_methods": tuple(excluded_methods), "explicit_hcd": hcd,
        "explicit_cid": cid, "sori_cid": sori,
    }


def _collision_energy(value):
    """Keep finite, nonnegative eV lists; never infer eV from another column."""
    if _is_missing(value):
        return None, "missing_collision_energy"
    if isinstance(value, Real) and not isinstance(value, (bool, np.bool_)):
        values = np.asarray([value])
    else:
        try:
            values = np.asarray(value)
        except (TypeError, ValueError):
            return None, "invalid_collision_energy"
    if values.ndim != 1 or values.dtype.kind not in "fiu":
        return None, "invalid_collision_energy"
    if values.size == 0:
        return None, "missing_collision_energy"
    if not np.isfinite(values).all() or (values < 0).any():
        return None, "invalid_collision_energy"
    return values.astype(np.float64).tolist(), None


_LIBRARY_RULES = {
    "enveda-180": {"ionization": "ESI", "fragmentation": None,
                   "source": "https://github.com/enveda/enveda-180/blob/main/data_processing/extraction/extract.py"},
    "pluskal_ms2": {"ionization": "ESI", "fragmentation": "HCD",
                    "source": "https://www.nature.com/articles/s41592-025-02813-0"},
}
_TRAP_FAMILIES = frozenset({"ion_trap", "ittof"})
_AMBIGUOUS_COLLISION_FAMILIES = frozenset({"orbitrap", "qft", "hybrid_ft", "itft", "hybrid_collision"})
_BEAM_CID_FAMILIES = frozenset({"timstof", "qtof", "triple_quad"})


def _classify_metadata(instrument, original, units, library):
    """Resolve explicit labels, documented library conventions and model capabilities."""
    evidence = _metadata_evidence(instrument, original, units)
    family = _instrument_family(instrument)
    convention = _LIBRARY_RULES.get(_text(library).lower(), {})
    result = {"family": family, "ionization": None, "fragmentation": None, "energy_regime": "unknown",
              "ionization_evidence": None, "fragmentation_evidence": None,
              "source_error": None, "fragmentation_error": None, "annotation_conflict": False}
    if evidence["forbidden_sources"]:
        result["source_error"] = "excluded_ionization"
        result["ionization_evidence"] = "explicit:" + ",".join(evidence["forbidden_sources"])
    elif evidence["explicit_esi"]:
        result.update(ionization="ESI", ionization_evidence="explicit:ESI")
    elif convention.get("ionization"):
        result.update(ionization="ESI", ionization_evidence=f"library:{_text(library)}:ESI")
    elif (family != "unknown" or re.search(r"(?<![A-Z])LC(?![A-Z])", _text(instrument).upper())) and not re.search(
        r"(?<![A-Z])GC(?![A-Z])", _text(instrument).upper()
    ):
        result.update(ionization="ESI", ionization_evidence=f"instrument:{family}:LC_MS_assumed_ESI")
    else:
        # An adduct alone cannot exclude APCI/APPI or prove ESI acquisition.
        result["source_error"] = "unknown_ionization"

    hcd, cid = evidence["explicit_hcd"], evidence["explicit_cid"]
    if evidence["excluded_methods"]:
        result["fragmentation_error"] = "excluded_fragmentation"
        result["fragmentation_evidence"] = "explicit:" + ",".join(evidence["excluded_methods"])
        return result
    if family == "ead_capable" and not (hcd or cid):
        result["fragmentation_error"] = "possible_ead"
        result["fragmentation_evidence"] = "instrument:ead_capable:method_unconfirmed"
        return result
    if evidence["sori_cid"]:
        result.update(fragmentation="CID", energy_regime="trap", fragmentation_evidence="explicit:SORI_CID")
    elif hcd or cid:
        explicit = "CID+HCD" if hcd and cid else ("HCD" if hcd else "CID")
        result.update(fragmentation=explicit, fragmentation_evidence=f"explicit:{explicit}")
        if family == "q_exactive":
            result.update(fragmentation="HCD", energy_regime="beam")
            if cid:
                result.update(annotation_conflict=True, fragmentation_evidence="instrument:q_exactive:HCD_overrides_explicit_CID")
        elif hcd and family in (_BEAM_CID_FAMILIES | _TRAP_FAMILIES | {"ead_capable"}):
            result.update(fragmentation="CID", energy_regime="unknown", annotation_conflict=True,
                          fragmentation_evidence=f"explicit:{explicit}|instrument:{family}:collision_type_conflict")
        elif hcd and cid:
            result.update(fragmentation="CID/HCD", energy_regime="unknown", annotation_conflict=True)
        elif hcd:
            result["energy_regime"] = "beam"
        elif family in _BEAM_CID_FAMILIES or family == "ead_capable":
            result["energy_regime"] = "beam"
        elif family in _TRAP_FAMILIES or family in {"itft", "hybrid_collision", "orbitrap"}:
            result["energy_regime"] = "trap"
    elif convention.get("fragmentation"):
        result.update(fragmentation=convention["fragmentation"], energy_regime="beam",
                      fragmentation_evidence=f"library:{_text(library)}:{convention['fragmentation']}")
        # A protocol inferred from a library cannot override incompatible hardware.
        if family in (_TRAP_FAMILIES | _BEAM_CID_FAMILIES):
            result.update(fragmentation="CID/HCD", energy_regime="unknown", annotation_conflict=True,
                          fragmentation_evidence=f"library:{_text(library)}|instrument:{family}:collision_type_conflict")
    elif family == "q_exactive":
        result.update(fragmentation="HCD", energy_regime="beam", fragmentation_evidence="instrument:q_exactive:HCD")
    elif family in _BEAM_CID_FAMILIES:
        result.update(fragmentation="CID", energy_regime="beam", fragmentation_evidence=f"instrument:{family}:beam_CID")
    elif family in _TRAP_FAMILIES:
        result.update(fragmentation="CID", energy_regime="trap", fragmentation_evidence=f"instrument:{family}:trap_CID")
    elif family in _AMBIGUOUS_COLLISION_FAMILIES:
        result.update(fragmentation="CID/HCD", fragmentation_evidence=f"instrument:{family}:collision_type_unknown")
    else:
        result["fragmentation_error"] = "unknown_fragmentation"
    return result


def _polarity(value):
    text = value.strip().lower() if isinstance(value, str) else _text(value).lower()
    if text in {"positive", "pos", "+", "+1", "1", "p"}:
        return "positive"
    if text in {"negative", "neg", "-", "-1", "n"}:
        return "negative"
    return None


def _unify_missing_columns(frame):
    """Use None for missing scalar metadata while preserving valid array cells."""
    for column in frame.columns:
        series = frame[column]
        mask = series.isna()
        if pd.api.types.is_string_dtype(series.dtype) or series.dtype == object:
            mask = mask | series.map(lambda value: isinstance(value, str) and _is_missing(value)).astype(bool)
        if mask.any():
            values = series.to_numpy(dtype=object, copy=True)
            values[mask.to_numpy(dtype=bool)] = None
            frame[column] = values
    return frame


def clean_training_spectra(
    df: pd.DataFrame,
    *,
    mass_column: str = "cleaned_exact_mass",
    precursor_ppm_threshold: float = 10.0,
    precursor_rounding_decimals: int | None = 2,
    mass_range: tuple[float, float] = (100.0, 1500.0),
    relative_intensity_threshold: float = 0.001,
    max_peaks: int = 255,
    min_peaks: int = 5,
    precursor_margin_da: float = 2.0,
    timstof_min_base_peak: float = 1000.0,
    show_progress: bool = True,
    verbose: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clean SMILES-processed spectra using R1-R10 and return a row-level audit.

    Parameters
    ----------
    df : pandas.DataFrame
        One row per spectrum. Required columns are mass_column, precursor_mz,
        adduct, ionization_mode, ms2_mzs and ms2_normalized_intensities.
        instrument_type, ingest_lib and original collision-energy annotations
        provide classification evidence. Unknown source/activation is dropped.
        Existing SMILES, fingerprints, cleaning_flags, row order and index are
        preserved. The input and its peak arrays are never modified in place.
    mass_column : str, default 'cleaned_exact_mass'
        Already computed neutral exact mass in Da. Upstream SMILES cleaning
        is trusted: no SMILES parsing, canonicalization or charge filtering.
    precursor_ppm_threshold : float, default 10
        Maximum abs(observed-theoretical)/theoretical * 1e6. Equality passes.
        Theory includes signed elemental adduct changes and electron mass.
    precursor_rounding_decimals : int or None, default 2
        If ppm exceeds the threshold, try a rounding fallback only when the
        stored precursor lies on this decimal grid. Keep and mark the spectrum
        if theoretical m/z lies in [observed-half_step, observed+half_step),
        where half_step = 0.5 * 10**(-decimals). The bounds assume round-half-up
        for positive m/z and are NOT expanded by the ppm tolerance. Accepts
        0 through 12; None disables the fallback. Stored trailing zeros cannot
        establish acquisition precision: this is a user-selected assumption.
        Neither observed precursor_mz nor the calculated error is corrected.
    mass_range : tuple of two floats, default (100, 1500)
        Inclusive bounds for mass_column.
    relative_intensity_threshold : float, default 0.001
        Keep peaks at least this fraction of the base peak after precursor
        capping and exact-m/z duplicate merging. 0.001 means 0.1 percent.
    max_peaks, min_peaks : int, default 255, 5
        Keep strongest max_peaks, then require at least min_peaks. Ties in
        intensity use ascending m/z. Flat final spectra are removed.
    precursor_margin_da : float, default 2
        Remove fragment m/z strictly above observed precursor_mz + margin.
    timstof_min_base_peak : float, default 1000
        Remove timsTOF spectra with finite positive raw base-peak counts below
        this value. Missing/invalid counts retain the spectrum with None and
        an issue. Other instruments' raw base counts become None.
    show_progress, verbose : bool, default True
        Display tqdm over rows and print initial/final and per-step counts.

    Returns
    -------
    df_result : pandas.DataFrame
        Retained spectra with updated peak arrays, num_peaks, adduct, polarity,
        collision_energy_ev and base_peak_intensity. Adds ionization_evidence,
        fragmentation_evidence, training_flags and calculated_precursor_error_ppm.
        The calculated error is signed: (observed-theoretical)/theoretical * 1e6;
        filtering uses its absolute value. Existing precursor_error_ppm values
        are not replaced with the newly calculated error. Metadata missing values use
        None, including numeric base counts (object column) and energy lists.
        Valid collision_energy_ev is a list; no raw-string energy conversion.
        Non-test single-charge monomer adducts become 'non_test_adduct', with
        no issue/flag for that categorization alone. Original adduct is used
        internally for mass validation. Existing adduct_orig is preserved.
        attrs['train_cleaning_summary'] contains counts, parameters, library
        conventions, observed metadata mappings, and peak-removal counters.
    df_issues : pandas.DataFrame
        One row per spectrum with any deletion/mark, with zero-based input
        row_position and original row_index. events holds step, action,
        issue_type, message and details. Final action is drop or mark; earlier
        events remain visible when a later step removes the spectrum.

    Notes
    -----
    Original R4 (MS level) is omitted: R1 ESI; R2 collision fragmentation;
    R3 energy; R4 low resolution; R5 adduct; R6 precursor error; R7 mass range;
    R8 peaks; R9 peak count/flat spectrum; R10 raw base counts.
    R6 fallback passes are flagged as precursor_rounding_rescue with their
    original calculated error and rounding interval in df_issues. Summary
    counters distinguish R6 rescues from rescues surviving all later filters.

    Evidence priority is explicit annotations > documented library convention
    > instrument inference. Adduct alone cannot prove ESI/collision acquisition.
    Instrument capabilities resolve benign naming conflicts (Q Exactive CID
    means HCD). Other collision-only uncertainty retains the spectrum with
    missing energy. Explicit non-ESI/noncollision evidence is never overridden.
    Unlabelled ZenoTOF/7600 spectra are counted before filtering and excluded.

    Low resolution means every finite positive input m/z is within 1e-7 Da
    (absolute tolerance, no relative tolerance) of two-decimal rounding, or a
    triple-quadrupole instrument. Individual NaN/Inf/nonpositive m/z peaks are
    removed with an issue before this check; malformed/nonnumeric/mismatched
    arrays are dropped. Nonpositive finite intensities are removed in R8.
    Final intensities have maximum 1, with no square-root transformation.

    No files are read or written and no library whitelist is applied. Routine
    peak/adduct normalization has counters but no per-spectrum problem flags.
    Library conventions are dataset-level inferences, not per-row proof of
    acquisition; their sources are included in the returned summary.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")
    if not df.columns.is_unique:
        raise ValueError("Input column names must be unique.")
    if not isinstance(mass_column, str):
        raise TypeError("mass_column must be a string.")
    required = {mass_column, "precursor_mz", "adduct", "ionization_mode", "ms2_mzs", "ms2_normalized_intensities"}
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"Required columns are missing: {missing}.")
    added = {"ionization_evidence", "fragmentation_evidence", "training_flags", "calculated_precursor_error_ppm"}
    if added.intersection(df.columns):
        raise ValueError("Training-cleaning output columns already exist; refusing to overwrite.")
    for name, value in (("precursor_ppm_threshold", precursor_ppm_threshold),
                        ("relative_intensity_threshold", relative_intensity_threshold),
                        ("precursor_margin_da", precursor_margin_da), ("timstof_min_base_peak", timstof_min_base_peak)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be a finite nonnegative number.")
    if relative_intensity_threshold > 1:
        raise ValueError("relative_intensity_threshold must not exceed 1.")
    if precursor_rounding_decimals is not None:
        if (isinstance(precursor_rounding_decimals, (bool, np.bool_))
                or not isinstance(precursor_rounding_decimals, Integral)
                or not 0 <= precursor_rounding_decimals <= 12):
            raise ValueError("precursor_rounding_decimals must be an integer from 0 to 12, or None.")
        precursor_rounding_decimals = int(precursor_rounding_decimals)
    if not isinstance(mass_range, tuple) or len(mass_range) != 2:
        raise ValueError("mass_range must be a (minimum, maximum) tuple.")
    mass_min, mass_max = (_positive_number(value, "mass_range bound") for value in mass_range)
    if mass_min > mass_max:
        raise ValueError("mass_range minimum must not exceed maximum.")
    for name, value in (("max_peaks", max_peaks), ("min_peaks", min_peaks)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    if max_peaks < min_peaks:
        raise ValueError("max_peaks must be at least min_peaks.")
    max_peaks, min_peaks = int(max_peaks), int(min_peaks)
    if not isinstance(show_progress, bool) or not isinstance(verbose, bool):
        raise TypeError("show_progress and verbose must be boolean.")

    columns = list(dict.fromkeys([mass_column, "precursor_mz", "adduct", "ionization_mode", "ms2_mzs",
                                 "ms2_normalized_intensities", "instrument_type", "ingest_lib",
                                 "collision_energy_ev", "collision_energy_orig", "collision_energy_orig_units",
                                 "base_peak_intensity"]))
    arrays = {name: df[name].to_numpy(copy=False) if name in df.columns else np.full(len(df), None, dtype=object)
              for name in columns}
    events_by_row, kept, outputs = [], [], []
    metadata_cache, metadata_counts = {}, Counter()
    peak_counts, issue_counts = Counter(), Counter()
    totals = Counter()
    steps = [{"step": f"R{i}", "input_spectra": 0, "retained_spectra": 0, "dropped_spectra": 0,
              "marked_spectra": 0, "retained_marked_spectra": 0} for i in range(1, 11)]

    # Count EAD-capable unlabelled spectra before any filtering, as requested.
    possible_ead = 0
    for instrument, original, units in zip(arrays["instrument_type"], arrays["collision_energy_orig"], arrays["collision_energy_orig_units"]):
        compact = re.sub(r"[^A-Z0-9]", "", _text(instrument).upper())
        if "ZENOTOF" in compact or "7600" in compact:
            evidence = _metadata_evidence(instrument, original, units)
            possible_ead += int(not (evidence["explicit_hcd"] or evidence["explicit_cid"] or evidence["excluded_methods"]))
    totals["possible_ead_input_spectra"] = possible_ead
    if verbose:
        print(f"Initial spectra: {len(df):,}; unlabelled EAD-capable spectra before filtering: {possible_ead:,}.")

    for position in tqdm(range(len(df)), desc="Clean training spectra", unit="spectrum", disable=not show_progress):
        events, flags = [], []
        dropped_at = None

        def event(step, action, issue_type, message, **details):
            nonlocal dropped_at
            events.append({"step": f"R{step}", "action": action, "issue_type": issue_type,
                           "message": message, "details": details})
            if action == "drop":
                dropped_at = step
            elif action == "mark" and issue_type not in flags:
                flags.append(issue_type)

        def finish():
            marked_steps = {item["step"] for item in events if item["action"] == "mark"}
            marked = False
            for number, counts in enumerate(steps, 1):
                counts["input_spectra"] += 1
                counts["marked_spectra"] += int(counts["step"] in marked_steps)
                marked = marked or counts["step"] in marked_steps
                if number == dropped_at:
                    counts["dropped_spectra"] += 1
                    break
                counts["retained_spectra"] += 1
                counts["retained_marked_spectra"] += int(marked)
            if events:
                issue_counts.update({item["issue_type"] for item in events})
                events_by_row.append({"row_position": position, "row_index": df.index[position],
                                     "ingest_lib": None if _is_missing(arrays["ingest_lib"][position]) else arrays["ingest_lib"][position],
                                     "action": "drop" if dropped_at else "mark",
                                     "actions": list(dict.fromkeys(item["action"] for item in events)),
                                     "steps": list(dict.fromkeys(item["step"] for item in events)),
                                     "issue_types": list(dict.fromkeys(item["issue_type"] for item in events)), "events": events})

        meta_key = tuple(_text(arrays[name][position]) for name in ("instrument_type", "collision_energy_orig", "collision_energy_orig_units", "ingest_lib"))
        if meta_key not in metadata_cache:
            metadata_cache[meta_key] = _classify_metadata(*meta_key)
        meta = metadata_cache[meta_key]
        metadata_counts[meta_key] += 1
        if meta["source_error"]:
            event(1, "drop", meta["source_error"], "Acquisition is not confirmed as ESI.", evidence=meta["ionization_evidence"])
            finish(); continue
        if meta["fragmentation_error"]:
            event(2, "drop", meta["fragmentation_error"], "Collision fragmentation is not confirmed.", evidence=meta["fragmentation_evidence"])
            finish(); continue
        if meta["annotation_conflict"]:
            event(2, "mark", "annotation_conflict", "Conflicting collision labels resolved using instrument capabilities; spectrum retained.",
                  evidence=meta["fragmentation_evidence"], energy_regime=meta["energy_regime"])

        if meta["energy_regime"] in {"trap", "unknown"}:
            energy = None
            reason = "ion_trap_energy_missing" if meta["energy_regime"] == "trap" else "uncertain_collision_energy"
            event(3, "mark", reason, "Collision energy is missing because its physical meaning is not comparable.")
        else:
            energy, reason = _collision_energy(arrays["collision_energy_ev"][position])
            if reason:
                event(3, "mark", reason, "Missing or invalid official eV is represented by None; no conversion from raw annotations.")

        try:
            mz, intensity = _read_peak_arrays(arrays["ms2_mzs"][position], arrays["ms2_normalized_intensities"][position])
        except (ValueError, TypeError, OverflowError) as exc:
            event(4, "drop", "invalid_peak_arrays", str(exc)); finish(); continue
        valid = np.isfinite(mz) & (mz > 0) & np.isfinite(intensity)
        if not valid.all():
            removed = int((~valid).sum())
            totals["invalid_individual_peaks_removed"] += removed
            event(4, "mark", "invalid_peaks_removed", "Removed only the invalid peak pairs; retained aligned valid pairs.", removed_peaks=removed)
            mz, intensity = mz[valid], intensity[valid]
            if not len(mz):
                event(4, "drop", "unusable_peaks", "No usable peak pairs remain."); finish(); continue
        rounded = bool(len(mz) and np.all(np.abs(mz - np.round(mz, 2)) <= 1e-7))
        if rounded or meta["family"] == "triple_quad":
            event(4, "drop", "low_resolution", "Spectrum meets the low-resolution exclusion rule.",
                  all_mz_two_decimals_or_less=rounded, triple_quadrupole=meta["family"] == "triple_quad")
            finish(); continue

        original_adduct = arrays["adduct"][position]
        try:
            signature = _parse_adduct(original_adduct)
        except (ValueError, TypeError, OverflowError) as exc:
            event(5, "drop", "invalid_adduct", str(exc)); finish(); continue
        multiplicity, charge, changes = signature
        reasons = []
        if abs(charge) != 1:
            reasons.append("multicharged_adduct")
        if multiplicity != 1:
            reasons.append("multimer_adduct")
        if multiplicity == 1 and not changes:
            reasons.append("bare_molecular_ion")
        mode = _polarity(arrays["ionization_mode"][position])
        if mode is None:
            reasons.append("unknown_ionization_mode")
        elif (charge > 0) != (mode == "positive"):
            reasons.append("adduct_polarity_conflict")
        if reasons:
            for reason in reasons:
                event(5, "drop", reason, "Adduct or polarity does not meet training requirements.", adduct=original_adduct)
            finish(); continue
        adduct = _adduct_spellings().get(signature, "non_test_adduct")
        if adduct == "non_test_adduct":
            totals["non_test_adduct_spectra"] += 1
        elif adduct != original_adduct:
            totals["adduct_spellings_changed"] += 1

        try:
            mass = _positive_number(arrays[mass_column][position], mass_column)
            precursor = _positive_number(arrays["precursor_mz"][position], "precursor_mz")
            theoretical = _theoretical_mz(mass, signature)
            calculated_ppm = (precursor - theoretical) / theoretical * 1e6
            ppm = abs(calculated_ppm)
        except (ValueError, TypeError, OverflowError) as exc:
            event(6, "drop", "invalid_precursor_mass", str(exc)); finish(); continue
        if ppm > precursor_ppm_threshold + 1e-8:
            bounds = _precursor_rounding_bounds(precursor, precursor_rounding_decimals)
            details = {
                "observed_mz": precursor, "theoretical_mz": theoretical,
                "error_ppm": ppm, "calculated_precursor_error_ppm": calculated_ppm,
                "threshold_ppm": float(precursor_ppm_threshold), "adduct": original_adduct,
                "rounding_decimals": precursor_rounding_decimals, "rounding_eligible": bounds is not None,
                "rounding_min_mz": float(bounds[0]) if bounds is not None else None,
                "rounding_max_mz": float(bounds[1]) if bounds is not None else None,
            }
            if bounds is not None and bounds[0] <= Decimal(str(theoretical)) < bounds[1]:
                event(6, "mark", "precursor_rounding_rescue",
                      "PPM exceeds threshold, but theoretical m/z lies in the lower-inclusive, upper-exclusive rounding interval; retained without changing precursor or error.",
                      **details)
                totals["precursor_rounding_rescued_spectra"] += 1
            else:
                event(6, "drop", "precursor_mass_mismatch",
                      "Observed precursor exceeds the permitted mass error and has no matching theoretical m/z in an eligible rounding interval.",
                      **details)
                finish(); continue
        if not mass_min <= mass <= mass_max:
            event(7, "drop", "mass_out_of_range", "Neutral exact mass is outside the inclusive permitted range.",
                  exact_mass=mass, minimum=mass_min, maximum=mass_max)
            finish(); continue

        mz, intensity, counters = _filter_peaks(mz, intensity, precursor, precursor_margin_da, relative_intensity_threshold, max_peaks)
        peak_counts.update(counters)
        totals["spectra_reaching_peak_filtering"] += 1
        if len(mz) < min_peaks:
            event(9, "drop", "insufficient_peaks", "Too few valid peaks remain after filtering.", num_peaks=len(mz), minimum=int(min_peaks))
            finish(); continue
        if np.all(intensity == intensity[0]):
            event(9, "drop", "flat_intensities", "All retained peak intensities are identical.")
            finish(); continue
        base_value = arrays["base_peak_intensity"][position]
        if meta["family"] == "timstof":
            try:
                base = _positive_number(base_value, "base_peak_intensity")
            except (ValueError, TypeError, OverflowError):
                base = None
                event(10, "mark", "missing_or_invalid_base_peak", "timsTOF count is unavailable; retain spectrum with None.")
            if base is not None and base < timstof_min_base_peak:
                event(10, "drop", "low_timstof_base_peak", "Raw timsTOF base-peak count is below threshold.",
                      base_peak_intensity=base, threshold=float(timstof_min_base_peak))
                finish(); continue
        else:
            base = None
            if not _is_missing(base_value):
                event(10, "mark", "base_peak_not_comparable", "Raw base-peak counts from non-timsTOF instruments are set to None.")
        kept.append(position)
        outputs.append((mz, intensity, len(mz), adduct, mode, energy, base, calculated_ppm,
                        meta["ionization_evidence"], meta["fragmentation_evidence"], flags))
        totals["non_test_adduct_retained_spectra"] += int(adduct == "non_test_adduct")
        totals["precursor_rounding_rescued_retained_spectra"] += int("precursor_rounding_rescue" in flags)
        totals["retained_peaks"] += len(mz)
        finish()

    result = df.iloc[kept].copy()
    output_columns = ("ms2_mzs", "ms2_normalized_intensities", "num_peaks", "adduct", "ionization_mode",
                      "collision_energy_ev", "base_peak_intensity", "calculated_precursor_error_ppm",
                      "ionization_evidence", "fragmentation_evidence", "training_flags")
    for index, name in enumerate(output_columns):
        values = [row[index] for row in outputs]
        if name == "num_peaks":
            result[name] = np.asarray(values, dtype=np.int64)
        elif name == "calculated_precursor_error_ppm":
            result[name] = np.asarray(values, dtype=np.float64)
        else:
            result[name] = _object_array(values)
    _unify_missing_columns(result)
    issues = pd.DataFrame(events_by_row, columns=_ISSUE_COLUMNS)
    issues["row_position"] = issues["row_position"].astype(np.int64)
    for counts in steps:
        counts["retained_fraction_of_initial"] = counts["retained_spectra"] / len(df) if len(df) else 0.0
    mapping = []
    for key, count in metadata_counts.items():
        mapping.append({"instrument_type": key[0] or None, "collision_energy_orig": key[1] or None,
                        "collision_energy_orig_units": key[2] or None, "ingest_lib": key[3] or None,
                        "n_spectra": count, **metadata_cache[key]})
    summary = {"input_spectra": len(df), "output_spectra": len(result), "dropped_spectra": len(df) - len(result),
               "marked_output_spectra": sum(bool(row[-1]) for row in outputs),
               "retained_fraction_of_initial": len(result) / len(df) if len(df) else 0.0,
               "step_statistics": steps, "issue_spectrum_counts": dict(issue_counts),
               "peak_statistics": dict(peak_counts), "metadata_mapping": mapping,
               "library_conventions": {key: dict(value) for key, value in _LIBRARY_RULES.items()},
               "rdkit_version": rdBase.rdkitVersion, "parameters": {
                   "mass_column": mass_column, "precursor_ppm_threshold": float(precursor_ppm_threshold),
                   "precursor_rounding_decimals": precursor_rounding_decimals,
                   "mass_range": (mass_min, mass_max), "relative_intensity_threshold": float(relative_intensity_threshold),
                   "max_peaks": int(max_peaks), "min_peaks": int(min_peaks), "precursor_margin_da": float(precursor_margin_da),
                   "timstof_min_base_peak": float(timstof_min_base_peak), "low_resolution_atol_da": 1e-7}, **dict(totals)}
    for name in ("non_test_adduct_spectra", "non_test_adduct_retained_spectra", "adduct_spellings_changed",
                 "invalid_individual_peaks_removed", "spectra_reaching_peak_filtering", "retained_peaks",
                 "precursor_rounding_rescued_spectra", "precursor_rounding_rescued_retained_spectra"):
        summary.setdefault(name, 0)
    result.attrs["train_cleaning_summary"] = summary
    if verbose:
        print(f"Training cleaning: {len(df):,} -> {len(result):,} spectra; dropped {summary['dropped_spectra']:,}; "
              f"marked retained {summary['marked_output_spectra']:,}; retained {summary['retained_fraction_of_initial']:.2%}.")
        report = pd.DataFrame(steps).rename(columns={"input_spectra": "entered", "retained_spectra": "retained",
                 "dropped_spectra": "dropped", "marked_spectra": "new_marks", "retained_marked_spectra": "retained_marked",
                 "retained_fraction_of_initial": "retained/initial"})
        report["retained/initial"] = report["retained/initial"].map(lambda value: f"{value:.2%}")
        print(report.to_string(index=False))
        print(f"non_test_adduct: {summary['non_test_adduct_spectra']:,} at R5; {summary['non_test_adduct_retained_spectra']:,} finally retained.")
        print(f"Precursor rounding rescue: {summary['precursor_rounding_rescued_spectra']:,} at R6; "
              f"{summary['precursor_rounding_rescued_retained_spectra']:,} finally retained.")
        print(f"Peak filtering covers {summary['spectra_reaching_peak_filtering']:,} spectra reaching R8; "
              f"these peak counters include spectra later removed at R9/R10: {dict(peak_counts)}")
        for name, count in sorted(issue_counts.items()):
            print(f"  {name}: {count:,} spectra")
    return result, issues
