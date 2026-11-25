"""Clean spectra, canonicalize structures and build packed fingerprint labels."""

from collections import Counter
from collections.abc import Mapping
from functools import lru_cache
from numbers import Integral, Real
import re

import numpy as np
import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
from tqdm.auto import tqdm

from .spectrum_mass import ELECTRON_MASS_DA, _atomic_masses


_MISSING_ADDUCT_TEXT = frozenset({"", "none", "null", "nan", "na", "n/a", "unknown", "-"})
_ADDUCT_SIGN_TRANSLATION = str.maketrans({
    "\u2212": "-", "\u2010": "-", "\u2011": "-", "\u2012": "-",
    "\u2013": "-", "\u2014": "-", "\ufe63": "-", "\uff0d": "-",
    "\uff0b": "+",
})
_ADDUCT_PATTERN = re.compile(
    r"\[(?P<multimer>[1-9][0-9]*)?M(?P<terms>(?:[+-][A-Za-z0-9]+)*)\]"
    r"(?P<charge>[1-9][0-9]*)?(?P<sign>[+-])"
)
_ADDUCT_TERM_PATTERN = re.compile(r"([+-])([A-Za-z0-9]+)")
_ADDUCT_FORMULA_TERM_PATTERN = re.compile(r"([1-9][0-9]*)?([A-Za-z][A-Za-z0-9]*)")
_ADDUCT_ATOM_PATTERN = re.compile(r"([A-Z][a-z]?)([1-9][0-9]*)?")


@lru_cache(maxsize=1)
def _adduct_element_symbols() -> frozenset[str]:
    """Read valid element symbols without asking RDKit to parse unknown names."""
    table = Chem.GetPeriodicTable()
    return frozenset(table.GetElementSymbol(number) for number in range(1, 119))


def _normalize_adduct_text(adduct: str) -> str:
    """Remove whitespace and normalize sign glyphs without changing element case."""
    if not isinstance(adduct, str):
        raise ValueError("adduct must be a string or a missing scalar.")
    return re.sub(r"\s+", "", adduct.translate(_ADDUCT_SIGN_TRANSLATION))


def _parse_adduct_signature(adduct: str) -> tuple[int, int, tuple[tuple[str, int], ...]]:
    """Return molecule count, signed charge and signed element-count changes.

    Explicit '[nM+formula-formula]z+' and negative-charge notation is accepted.
    Formula coefficients and atom counts are combined before cancellation of
    gains and losses. The signature preserves charge and molecule count;
    equality of floating-point mass alone never defines an equivalent adduct.
    Leading numbers on terms mean formula multipliers, not isotope labels.
    Unknown symbols, isotope brackets, radical markers and aliases are rejected.
    """
    text = _normalize_adduct_text(adduct)
    match = _ADDUCT_PATTERN.fullmatch(text)
    if match is None:
        raise ValueError(f"Unsupported or ambiguous adduct notation: {adduct!r}.")
    multimer = int(match.group("multimer") or "1")
    charge = int(match.group("charge") or "1")
    if match.group("sign") == "-":
        charge = -charge

    elements = _adduct_element_symbols()
    delta = Counter()
    for sign, term in _ADDUCT_TERM_PATTERN.findall(match.group("terms")):
        parsed = _ADDUCT_FORMULA_TERM_PATTERN.fullmatch(term)
        if parsed is None:
            raise ValueError(f"Unsupported adduct term: {term!r}.")
        multiplier_text, formula = parsed.groups()
        if formula == "Ac":
            raise ValueError("The adduct term 'Ac' is ambiguous and needs an explicit elemental formula.")
        multiplier = int(multiplier_text or "1") * (1 if sign == "+" else -1)
        position = 0
        for atom in _ADDUCT_ATOM_PATTERN.finditer(formula):
            if atom.start() != position:
                raise ValueError(f"Unsupported elemental formula in adduct: {formula!r}.")
            symbol, count_text = atom.groups()
            if symbol not in elements:
                raise ValueError(f"Unknown element {symbol!r} in adduct formula {formula!r}.")
            delta[symbol] += multiplier * int(count_text or "1")
            position = atom.end()
        if position != len(formula) or position == 0:
            raise ValueError(f"Unsupported elemental formula in adduct: {formula!r}.")

    return multimer, charge, tuple(sorted((symbol, count) for symbol, count in delta.items() if count))


def _hill_formula(counts: dict[str, int]) -> str:
    """Render positive elemental counts in Hill order, omitting counts of one."""
    symbols = sorted(counts)
    if "C" in counts:
        symbols = ["C"] + (["H"] if "H" in counts else []) + [
            symbol for symbol in symbols if symbol not in {"C", "H"}
        ]
    return "".join(symbol + (str(counts[symbol]) if counts[symbol] != 1 else "") for symbol in symbols)


@lru_cache(maxsize=1)
def _preferred_adduct_spellings() -> dict[tuple, str]:
    """Keep established spellings for common ions and water-loss annotations."""
    preferred = [
        "[2M+C2H4O2-H]-", "[2M+CH2O2-H]-", "[2M+H]+", "[2M+Na]+", "[2M-H]-",
        "[M+Br]-", "[M+C2H4O2-H]-", "[M+CH2O2-H]-", "[M+Cl]-",
        "[M+H]+", "[M+K]+", "[M+NH4]+", "[M+Na]+",
        "[M-2H2O+H]+", "[M-H2O+H]+", "[M-H2O]+", "[M-H]-", "[M]+", "[M]-",
        "[M+2H]2+", "[M+3H]3+", "[M-2H]2-", "[M-3H]3-",
        "[M+2Na]2+", "[M+3Na]3+", "[M+H+Na]2+", "[M+2H+Na]3+", "[M+H+2Na]3+",
        "[M+2K]2+", "[M+3K]3+", "[M+H+K]2+", "[M+2NH4]2+", "[M+3NH4]3+",
    ]
    preferred.extend(f"[M-{count}H2O+H]+" for count in range(3, 6))
    spellings = {}
    for adduct in preferred:
        spellings.setdefault(_parse_adduct_signature(adduct), adduct)
    return spellings


@lru_cache(maxsize=4096)
def _canonicalize_adduct_text(adduct: str) -> str | None:
    """Cache deterministic normalization for repeated source-library spellings."""
    text = _normalize_adduct_text(adduct)
    if text.lower() in _MISSING_ADDUCT_TEXT:
        return None
    signature = _parse_adduct_signature(text)
    preferred = _preferred_adduct_spellings().get(signature)
    if preferred is not None:
        return preferred
    multimer, charge, delta = signature
    gains = {symbol: count for symbol, count in delta if count > 0}
    losses = {symbol: -count for symbol, count in delta if count < 0}
    molecule = (str(multimer) if multimer != 1 else "") + "M"
    terms = ("+" + _hill_formula(gains) if gains else "")
    terms += "-" + _hill_formula(losses) if losses else ""
    charge_text = str(abs(charge)) if abs(charge) != 1 else ""
    return f"[{molecule}{terms}]{charge_text}{'+' if charge > 0 else '-'}"


def _canonicalize_adduct(value) -> str | None:
    """Normalize equivalent explicit adducts, returning None for missing values.

    Invalid or ambiguous nonmissing values raise ValueError so the caller can
    record them without guessing a charge, composition or ionization mode.
    Equivalent net elemental changes share a spelling, while the original
    annotation should remain available in a separate provenance column.
    """
    if isinstance(value, str):
        return _canonicalize_adduct_text(value)
    if pd.api.types.is_scalar(value) and pd.isna(value):
        return None
    raise ValueError("adduct must be a string or a missing scalar.")


TARGET_LIBRARIES = (
    "enveda-180", "pluskal_ms2", "riken", "gnps", "massbank", "mona",
    "spectraverse", "msdial",
)
_ISSUE_COLUMNS = [
    "row_position", "row_index", "ingest_lib", "field", "issue_code",
    "severity", "action", "message",
]


def _missing_metadata(value) -> bool:
    """Recognize missing scalars without treating numeric zero as missing."""
    if isinstance(value, str):
        return value.strip().lower() in _MISSING_ADDUCT_TEXT
    return bool(pd.api.types.is_scalar(value) and pd.isna(value))


@lru_cache(maxsize=512)
def _instrument_flags(text: str) -> tuple[str | None, bool, bool]:
    """Return exclusion reason, low-resolution evidence and recognized status."""
    upper = text.upper().strip()
    compact = re.sub(r"[^A-Z0-9]", "", upper)
    for name in ("MALDI", "FAB", "APCI", "APPI"):
        if name in compact:
            return name, False, True
    if "INSOURCECID" in compact:
        return "in source CID", False, True
    if re.search(r"(?:^|[^A-Z])EI(?:$|[^A-Z])", upper) or compact.startswith("GCEI"):
        return "EI", False, True

    # Hybrid analyzers must be checked before ion-trap substrings.
    if any(token in compact for token in (
        "ORBITRAP", "QEXACTIVE", "QEHF", "TOF", "ITFT", "QITFT", "QFT",
        "HYBRIDFT", "HRMS", "FTICR", "SYNAPT", "IMPACTHD",
    )) or re.search(r"(?:^|[^A-Z])FT(?:$|[^A-Z])", upper):
        return None, False, True
    if any(token in compact for token in ("IONTRAP", "QQQ", "QIT", "LTQ", "QUADRUPOLE")) or compact in {
        "IT", "LIT", "QQ", "Q", "ESIIT", "LCESIIT", "ESIQQ", "LCESIQQ", "LCESIQ",
    }:
        return None, True, True
    if re.search(r"(?:^|[^A-Z])(?:NANO)?ESI(?:$|[^A-Z])", upper):
        return None, False, True
    return None, False, False


def _object_values(values: list) -> np.ndarray:
    """Build a one-dimensional object column, including equal-length lists."""
    output = np.empty(len(values), dtype=object)
    for i, value in enumerate(values):
        output[i] = value
    return output


_EXTRA_ADDUCT_SPELLINGS = (
    "[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Na]+",
    "[M+K]+", "[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+Cl]-",
)


@lru_cache(maxsize=1)
def _extra_adduct_spellings() -> dict[tuple, str]:
    """Map the ten requested elemental signatures to their exact spellings."""
    return {_parse_adduct_signature(value): value for value in _EXTRA_ADDUCT_SPELLINGS}


@lru_cache(maxsize=4096)
def _extra_adduct_info(adduct: str) -> tuple[tuple[str, ...], str]:
    """Classify excluded ions and rename only the ten requested signatures."""
    signature = _parse_adduct_signature(adduct)
    multimer, charge, delta = signature
    reasons = []
    if abs(charge) > 1:
        reasons.append("multicharged_adduct")
    if multimer > 1:
        reasons.append("multimer_adduct")
    if multimer == 1 and abs(charge) == 1 and not delta:
        reasons.append("bare_molecular_ion")
    return tuple(reasons), _extra_adduct_spellings().get(signature, adduct)


@lru_cache(maxsize=512)
def _extra_has_ion_trap(instrument: str) -> bool:
    """Recognize explicit trap names without treating every Orbitrap as a trap."""
    upper = instrument.upper()
    compact = re.sub(r"[^A-Z0-9]", "", upper)
    return (
        any(token in compact for token in ("ITFT", "ITTOF", "LTQ", "IONTRAP"))
        or re.search(r"(?<![A-Z])(?:QIT|LIT|IT)(?![A-Z])", upper) is not None
        or compact in {"ESIIT", "LCESIIT", "ESIQIT", "LCESIQIT", "ESILIT", "LCESILIT"}
    )


@lru_cache(maxsize=8192)
def _extra_collision_rule(instrument: str, original: str) -> tuple[str, bool]:
    """Apply explicit HCD, explicit CID, then instrument-name precedence."""
    has_trap = _extra_has_ion_trap(instrument)
    upper = original.upper()
    has_hcd = re.search(r"(?<![A-Z])HCD(?![A-Z])", upper) is not None
    has_cid = re.search(r"(?<![A-Z])CID(?![A-Z])", upper) is not None
    if has_hcd:
        return "explicit_hcd", has_trap or has_cid
    if has_cid:
        return "explicit_cid", False
    return ("ion_trap" if has_trap else "keep"), False


def clean_all_libs_data(
    df_spectra: pd.DataFrame,
    *,
    relative_intensity_floor: float | None = 0.001,
    maximum_mz_above_precursor: float | None = 2,
    minimum_peak_count: int | None = 5,
    maximum_peak_count: int | None = 127,
    renormalize: bool = True,
    unknown_instrument_policy: str = "keep",
    invalid_peak_policy: str = "drop_spectrum",
    unknown_adduct_policy: str = "drop",
    adduct_mode_conflict_policy: str = "drop",
    gnps_untrusted_base_peaks: tuple[float, ...] | None = (1, 100, 999, 1000),
    show_progress: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Clean peaks and metadata for the eight selected training libraries.

    Parameters
    ----------
    df_spectra : pandas.DataFrame
        One spectrum per row. Requires ingest_lib, ms2_mzs, and
        ms2_normalized_intensities. Optional ms2_intensities must align with
        peaks. Structure, formula, and molecular-mass fields are not required
        or inspected, and no molecular-mass column is added.
        Other columns, saved row labels, and retained row order are preserved.
    relative_intensity_floor : float or None, default 0.001
        Keep intensities at least this fraction of the original spectrum's
        maximum, before either peak filter or renormalization. Values must
        be in [0, 1]. None disables the filter.
    maximum_mz_above_precursor : float or None, default 2
        Keep m/z <= precursor_mz + this nonnegative margin. None disables
        the filter. An invalid or missing precursor skips only this filter
        and is recorded; precursor_mz itself is never repaired or inferred.
    minimum_peak_count : int or None, default 5
        Minimum retained peaks after all filters and the peak cap. None
        disables this count threshold; an empty spectrum is always removed.
    maximum_peak_count : int or None, default 127
        Keep at most this many strongest surviving peaks. Ties favor original
        peak positions. Retained peaks stay in their original order. None
        disables the cap. Peak-count parameters must be positive integers.
    renormalize : bool, default True
        Divide surviving ms2_normalized_intensities by their maximum after
        peak filtering and capping, so the largest retained value is 1.
        A surviving spectrum with zero maximum is removed and recorded.
        False preserves the retained normalized-intensity values. Raw
        ms2_intensities are only filtered, and base_peak_intensity is never
        recomputed from the surviving peaks.
    unknown_instrument_policy : {'keep', 'drop'}, default 'keep'
        Record missing or unrecognized instrument types and keep or remove
        their spectra. Recognized analyzer-only names such as Orbitrap remain
        usable. Explicit EI, FAB, MALDI, APCI, APPI and in-source CID are removed.
    invalid_peak_policy : {'drop_spectrum', 'drop_peaks'}, default 'drop_spectrum'
        Handle nonfinite/nonpositive m/z and nonfinite/negative intensities.
        Array shape or length errors always remove the whole spectrum.
    unknown_adduct_policy : {'drop', 'keep', 'missing'}, default 'drop'
        Record unsupported adduct notation and remove the spectrum by
        default. 'keep' retains its original value; 'missing' replaces it
        with None. Missing input adducts remain missing. Explicit equivalent
        adducts share a spelling, preserving multiplicity and signed charge.
    adduct_mode_conflict_policy : {'keep', 'drop'}, default 'drop'
        Record an explicit adduct charge conflicting with positive/negative
        ionization_mode and keep or remove that spectrum. Neither input
        annotation is corrected using the other one.
    gnps_untrusted_base_peaks : tuple of float or None, default (1, 100, 999, 1000)
        GNPS-only base-peak values to replace with NaN. None makes all GNPS
        base peaks missing; an empty tuple retains all valid positive values.
        No spectrum is removed merely because its base peak is missing/small.
    show_progress : bool, default False
        Display row-processing progress. Does not write logs or data files.

    Returns
    -------
    cleaned : pandas.DataFrame
        Updated peak arrays, num_peaks, adduct, collision_energy_ev and
        base_peak_intensity, plus adduct_before_cleaning, is_low_resolution
        and low_resolution_reasons. Missing/invalid collision energy and
        missing/untrusted base peaks both use np.nan. Valid energies remain
        lists. Original adduct_orig, structure and existing mass columns are
        unchanged. The input is not modified.
    df_issues : pandas.DataFrame
        Row positions and original index labels with field, issue_code,
        severity, action and message. Records exclusions and exceptional
        metadata handling only for the eight requested libraries. Other
        sources are silently skipped and counted only in info_list.
        Ordinary missing energy/base peaks and routine
        peak filtering are counted in info_list, without one issue per peak.
    info_list : list of str
        Input/output counts per source, peak-filter counts and metadata counts.

    Notes
    -----
    Low-resolution flags are evidence, not measured resolving power: a known
    low-resolution analyzer or all original valid m/z values on a 0.1-Da grid
    sets the flag. High-resolution hybrids are not classified by 'IT' alone.
    Low-resolution spectra are retained. No grouping, splitting,
    structure parsing, mass calculation/filtering,
    fingerprint generation or automatic saving is performed. Read the input
    with pandas.read_parquet, then pass the resulting DataFrame here.
    """
    if not isinstance(df_spectra, pd.DataFrame):
        raise TypeError("df_spectra must be a pandas DataFrame.")
    if not df_spectra.columns.is_unique:
        raise ValueError("DataFrame column names must be unique.")
    for name, value in {
        "relative_intensity_floor": relative_intensity_floor,
        "maximum_mz_above_precursor": maximum_mz_above_precursor,
    }.items():
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{name} must be a real number or None.")
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative.")
    if relative_intensity_floor is not None and relative_intensity_floor > 1:
        raise ValueError("relative_intensity_floor must be in [0, 1].")
    for name, value in (("minimum_peak_count", minimum_peak_count), ("maximum_peak_count", maximum_peak_count)):
        if value is not None:
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise TypeError(f"{name} must be an integer or None.")
            if value < 1:
                raise ValueError(f"{name} must be positive.")
    if minimum_peak_count is not None and maximum_peak_count is not None and maximum_peak_count < minimum_peak_count:
        raise ValueError("maximum_peak_count must be at least minimum_peak_count.")
    for name, value, allowed in (
        ("unknown_instrument_policy", unknown_instrument_policy, {"keep", "drop"}),
        ("invalid_peak_policy", invalid_peak_policy, {"drop_spectrum", "drop_peaks"}),
        ("unknown_adduct_policy", unknown_adduct_policy, {"drop", "keep", "missing"}),
        ("adduct_mode_conflict_policy", adduct_mode_conflict_policy, {"keep", "drop"}),
    ):
        if not isinstance(value, str) or value not in allowed:
            raise ValueError(f"{name} must be one of {sorted(allowed)}.")
    if not isinstance(show_progress, bool):
        raise TypeError("show_progress must be a boolean.")
    if not isinstance(renormalize, bool):
        raise TypeError("renormalize must be a boolean.")
    if gnps_untrusted_base_peaks is not None:
        if not isinstance(gnps_untrusted_base_peaks, (tuple, list, set, frozenset, np.ndarray)):
            raise TypeError("gnps_untrusted_base_peaks must be a numeric sequence or None.")
        if any(isinstance(v, bool) or not isinstance(v, Real) or not np.isfinite(v) or v <= 0 for v in gnps_untrusted_base_peaks):
            raise ValueError("Untrusted base-peak sentinels must be finite positive numbers.")
        untrusted_base_peaks = set(gnps_untrusted_base_peaks)

    required = ["ingest_lib", "ms2_mzs", "ms2_normalized_intensities"]
    missing = [column for column in required if column not in df_spectra]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")
    wanted = set(required) | {
        "ms2_intensities", "instrument_type", "precursor_mz", "adduct", "ionization_mode",
        "adduct_before_cleaning", "collision_energy_ev", "base_peak_intensity",
    }
    columns = [column for column in df_spectra if column in wanted]
    has_raw = "ms2_intensities" in columns
    issues, updates, retained_positions = [], [], []
    counts = Counter()

    def issue(position, label, source, field, code, action, message, severity="warning"):
        issues.append(dict(zip(_ISSUE_COLUMNS, (
            position, label, source, field, code, severity, action, message,
        ))))
        counts[code] += 1

    rows = df_spectra[columns].itertuples(index=True, name=None)
    for position, values in enumerate(tqdm(
        rows, total=len(df_spectra), desc="Clean all libraries", unit="spectrum",
        disable=not show_progress, leave=False,
    )):
        label, row = values[0], dict(zip(columns, values[1:]))
        source = row["ingest_lib"]
        if not isinstance(source, str) or source not in TARGET_LIBRARIES:
            counts["excluded_source"] += 1
            continue
        instrument = row.get("instrument_type")
        exclusion, instrument_low, known = _instrument_flags(instrument) if isinstance(instrument, str) and not _missing_metadata(instrument) else (None, False, False)
        if exclusion:
            issue(position, label, source, "instrument_type", "excluded_ionization", "drop_spectrum", f"Excluded instrument/fragmentation annotation: {instrument!r} ({exclusion}).", "info")
            continue
        if not known:
            action = "keep_spectrum" if unknown_instrument_policy == "keep" else "drop_spectrum"
            issue(position, label, source, "instrument_type", "unknown_instrument", action, f"Cannot classify instrument annotation: {instrument!r}.")
            if unknown_instrument_policy == "drop":
                continue
        try:
            mzs = np.asarray(row["ms2_mzs"], dtype=np.float64)
            intensities = np.asarray(row["ms2_normalized_intensities"], dtype=np.float64)
            raw = np.asarray(row["ms2_intensities"]) if has_raw else None
            if mzs.ndim != 1 or intensities.shape != mzs.shape:
                raise ValueError("m/z and normalized intensity arrays must be aligned 1-D arrays.")
            if raw is not None and (raw.ndim != 1 or raw.shape != mzs.shape):
                raise ValueError("Raw intensities must align with m/z and normalized intensities.")
        except (TypeError, ValueError, OverflowError) as exc:
            issue(position, label, source, "peaks", "invalid_peak_arrays", "drop_spectrum", str(exc), "error")
            continue
        valid = np.isfinite(mzs) & (mzs > 0) & np.isfinite(intensities) & (intensities >= 0)
        if not valid.all():
            drop = invalid_peak_policy == "drop_spectrum"
            issue(position, label, source, "peaks", "invalid_peak_values", "drop_spectrum" if drop else "drop_peaks", f"Found {int((~valid).sum())} invalid peak pairs.", "error" if drop else "warning")
            if drop:
                continue
        if not valid.any() or not (intensities[valid] > 0).any():
            issue(position, label, source, "peaks", "no_positive_intensity", "drop_spectrum", "No valid peak has positive intensity.", "error")
            continue
        original_maximum = float(intensities[valid].max())
        low_reasons = []
        if instrument_low:
            low_reasons.append(f"instrument_type:{instrument}")
        # Assess the input precision before filtering/capping can change it.
        if np.all(np.abs(mzs[valid] - np.round(mzs[valid], decimals=1)) <= 1e-8):
            low_reasons.append("mz_on_0.1_Da_grid")
        keep = valid.copy()
        counts["peaks_before_filtering"] += len(mzs)
        if relative_intensity_floor is not None:
            keep &= intensities >= relative_intensity_floor * original_maximum
        counts["peaks_after_intensity_filter"] += int(keep.sum())
        if maximum_mz_above_precursor is not None:
            precursor = row.get("precursor_mz")
            if isinstance(precursor, bool) or not isinstance(precursor, Real) or not np.isfinite(precursor) or precursor <= 0:
                issue(position, label, source, "precursor_mz", "invalid_precursor_for_filter", "skip_precursor_filter", "Kept precursor unchanged; skipped the precursor-m/z peak cutoff.")
            else:
                keep &= mzs <= precursor + maximum_mz_above_precursor
        counts["peaks_after_precursor_filter"] += int(keep.sum())
        selected = np.flatnonzero(keep)
        if maximum_peak_count is not None and len(selected) > maximum_peak_count:
            strongest = np.argsort(-intensities[selected], kind="stable")[:maximum_peak_count]
            selected = np.sort(selected[strongest])
        counts["peaks_after_cap"] += len(selected)
        if not len(selected) or (minimum_peak_count is not None and len(selected) < minimum_peak_count):
            issue(position, label, source, "num_peaks", "too_few_peaks", "drop_spectrum", f"Only {len(selected)} peaks remain after filtering and capping.", "info")
            continue

        retained_intensities = intensities[selected]
        if renormalize:
            retained_maximum = float(retained_intensities.max())
            if retained_maximum <= 0:
                issue(position, label, source, "ms2_normalized_intensities", "zero_intensity_after_filtering", "drop_spectrum", "Surviving peaks have zero maximum intensity and cannot be renormalized.", "error")
                continue
            retained_intensities = retained_intensities / retained_maximum

        original_adduct = row.get("adduct")
        recognized_adduct = True
        try:
            adduct = _canonicalize_adduct(original_adduct)
        except ValueError as exc:
            recognized_adduct = False
            adduct = original_adduct if unknown_adduct_policy == "keep" else None
            action = {
                "drop": "drop_spectrum", "keep": "keep_value", "missing": "set_missing",
            }[unknown_adduct_policy]
            issue(position, label, source, "adduct", "unsupported_adduct", action, str(exc))
            if unknown_adduct_policy == "drop":
                continue
        if adduct is None:
            counts["missing_adduct"] += 1
        elif isinstance(original_adduct, str) and adduct != original_adduct:
            counts["adduct_changed"] += 1

        mode = row.get("ionization_mode")
        mode = mode.strip().lower() if isinstance(mode, str) else None
        if recognized_adduct and adduct and mode in {"positive", "negative"}:
            expected_sign = "+" if mode == "positive" else "-"
            if adduct[-1] != expected_sign:
                action = "keep_spectrum" if adduct_mode_conflict_policy == "keep" else "drop_spectrum"
                issue(position, label, source, "adduct/ionization_mode", "adduct_mode_conflict", action, f"Adduct {adduct!r} conflicts with ionization_mode={mode!r}; neither field was inferred from the other.")
                if adduct_mode_conflict_policy == "drop":
                    continue

        energy = row.get("collision_energy_ev")
        if _missing_metadata(energy):
            energy = np.nan
        else:
            try:
                values = np.asarray(energy)
                if values.ndim != 1 or values.dtype.kind not in "iuf" or not np.isfinite(values).all() or (values < 0).any():
                    raise ValueError("collision_energy_ev must be a finite nonnegative numeric list in eV.")
                energy = values.astype(np.float64).tolist() if len(values) else np.nan
            except (TypeError, ValueError, OverflowError) as exc:
                energy = np.nan
                issue(position, label, source, "collision_energy_ev", "invalid_collision_energy", "set_missing", str(exc))
        if _missing_metadata(energy):
            counts["missing_collision_energy"] += 1
        base_peak = row.get("base_peak_intensity")
        if _missing_metadata(base_peak):
            base_peak = np.nan
        else:
            try:
                if isinstance(base_peak, (bool, np.bool_)):
                    raise ValueError("Boolean base-peak intensity is invalid.")
                base_peak = float(base_peak)
                if not np.isfinite(base_peak) or base_peak <= 0:
                    raise ValueError("base_peak_intensity must be finite and positive, or missing.")
            except (TypeError, ValueError, OverflowError) as exc:
                base_peak = np.nan
                issue(position, label, source, "base_peak_intensity", "invalid_base_peak", "set_missing", str(exc))
        if source == "gnps" and np.isfinite(base_peak) and (gnps_untrusted_base_peaks is None or base_peak in untrusted_base_peaks):
            issue(position, label, source, "base_peak_intensity", "untrusted_base_peak", "set_missing", f"GNPS base-peak value {base_peak:g} is excluded by the configured metadata rule.")
            base_peak = np.nan
        if not np.isfinite(base_peak):
            counts["missing_base_peak"] += 1
        counts["low_resolution_flagged"] += bool(low_reasons)
        if renormalize:
            counts["spectra_renormalized"] += 1
        update = {
            "ms2_mzs": mzs[selected], "ms2_normalized_intensities": retained_intensities,
            "num_peaks": len(selected), "adduct": adduct,
            "adduct_before_cleaning": row.get("adduct_before_cleaning", original_adduct),
            "collision_energy_ev": energy, "base_peak_intensity": base_peak,
            "is_low_resolution": bool(low_reasons),
            "low_resolution_reasons": low_reasons,
        }
        if has_raw:
            update["ms2_intensities"] = raw[selected]
        retained_positions.append(position)
        updates.append(update)

    cleaned = df_spectra.iloc[retained_positions].copy()
    object_columns = [
        "ms2_mzs", "ms2_normalized_intensities", "adduct", "adduct_before_cleaning",
        "collision_energy_ev", "low_resolution_reasons",
    ] + (["ms2_intensities"] if has_raw else [])
    for name in object_columns:
        cleaned[name] = _object_values([row[name] for row in updates])
    for name, dtype in (("num_peaks", np.int64), ("base_peak_intensity", np.float64), ("is_low_resolution", bool)):
        cleaned[name] = np.asarray([row[name] for row in updates], dtype=dtype)
    initial_sources = df_spectra["ingest_lib"].value_counts()
    retained_sources = cleaned["ingest_lib"].value_counts()
    info_list = [f"Initial spectra: {len(df_spectra)}. Retained spectra: {len(cleaned)}."]
    info_list.append("No structure parsing, mass calculation or mass filtering was performed.")
    info_list.append(
        "Retained normalized intensities were renormalized to a maximum of 1 after peak filtering and capping."
        if renormalize else "Intensity renormalization disabled; retained intensity values were not rescaled."
    )
    info_list.extend(f"{library}: retained {int(retained_sources.get(library, 0))}/{int(initial_sources.get(library, 0))} spectra." for library in TARGET_LIBRARIES)
    info_list.extend(f"{name}: {value}." for name, value in sorted(counts.items()))
    info_list.append("Peak counters cover spectra reaching peak filtering, before final spectrum exclusions.")
    return cleaned, pd.DataFrame(issues, columns=_ISSUE_COLUMNS), info_list


def _molecule_element_counts(molecule) -> dict[str, int]:
    """Count all atoms, including implicit and bracket-specified hydrogens."""
    counts = Counter()
    for atom in molecule.GetAtoms():
        if atom.GetAtomicNum() < 1 or atom.GetAtomicNum() > 118:
            raise ValueError("Structure contains a dummy or unsupported atom.")
        counts[atom.GetSymbol()] += 1
        # Explicit hydrogen neighbors are already atoms in the graph; do not
        # count those twice when adding an atom's implicit/bracket H count.
        counts["H"] += atom.GetTotalNumHs(includeNeighbors=False)
    return {symbol: int(count) for symbol, count in counts.items() if count}


def _canonicalize_structure_for_spectrum(
    smiles, enumerator, *, multi_fragment_policy: str, smiles_parser=None,
) -> dict:
    """Inspect a structure, then produce canonical structure metadata once.

    Isotopes, radicals and net charge are checked before hydrogen removal or
    tautomer processing. Partial enumeration uses Canonicalize on the original
    molecule as an explicit fallback and retains its outputs as needs_review.
    The caller controls RDKit log suppression and expands results to spectra.
    An optional parser must preserve removeHs=False and return a private Mol.
    """
    if multi_fragment_policy not in {"drop", "keep"}:
        raise ValueError("multi_fragment_policy must be 'drop' or 'keep'.")
    record = {
        "canonicalize_smiles": None,
        "canonicalize_inchikey14": None,
        "canonicalize_molecular_formula": None,
        "canonicalize_exact_mass": np.nan,
        "element_counts": None,
        "status": "failed",
        "stage": None,
        "error": None,
        "tautomer_status": None,
        "num_tautomers": None,
        "exclusions": [],
        "net_charge": None,
    }
    stage = "input"
    try:
        if not isinstance(smiles, str) or not smiles.strip():
            raise ValueError("SMILES is missing, empty, or is not a string.")
        stage = "parse"
        parameters = Chem.SmilesParserParams()
        parameters.removeHs = False
        parse = Chem.MolFromSmiles if smiles_parser is None else smiles_parser
        molecule = parse(smiles, parameters)
        if molecule is None or molecule.GetNumAtoms() == 0:
            raise ValueError("SMILES could not be parsed as a nonempty molecule.")

        stage = "structure_checks"
        atoms = tuple(molecule.GetAtoms())
        charge = sum(atom.GetFormalCharge() for atom in atoms)
        record["net_charge"] = int(charge)
        if any(atom.GetIsotope() != 0 for atom in atoms):
            record["exclusions"].append("isotope_structure")
        if any(atom.GetNumRadicalElectrons() > 0 for atom in atoms):
            record["exclusions"].append("radical_structure")
        if charge != 0:
            record["exclusions"].append("nonzero_net_charge")
        if multi_fragment_policy == "drop" and len(Chem.GetMolFrags(molecule)) > 1:
            record["exclusions"].append("multiple_fragments")
        if record["exclusions"]:
            record.update(
                status="excluded", stage=stage,
                error="Structure excluded by: " + ", ".join(record["exclusions"]) + ".",
            )
            return record
        original_counts = _molecule_element_counts(molecule)

        stage = "remove_hydrogens"
        source = Chem.RemoveHs(molecule)
        stage = "tautomer_enumeration"
        enumeration = enumerator.Enumerate(source)
        record["tautomer_status"] = str(enumeration.status)
        record["num_tautomers"] = len(enumeration)
        incomplete = enumeration.status != rdMolStandardize.TautomerEnumeratorStatus.Completed
        if incomplete:
            fallback_message = (
                f"Tautomer enumeration did not complete ({enumeration.status}); "
                "used TautomerEnumerator.Canonicalize on the original molecule "
                "and retained its result for review."
            )
            stage = "canonicalize_fallback"
            canonical = enumerator.Canonicalize(source)
        else:
            if len(enumeration) == 0:
                raise ValueError("Completed tautomer enumeration returned no molecules.")
            stage = "canonical_selection"
            canonical = enumerator.PickCanonical(enumeration)
        if canonical is None or canonical.GetNumAtoms() == 0:
            raise ValueError("Canonical tautomer selection returned no molecule.")

        stage = "remove_stereo"
        Chem.RemoveStereochemistry(canonical)
        stage = "canonical_validation"
        if any(atom.GetIsotope() != 0 for atom in canonical.GetAtoms()):
            raise ValueError("Canonical structure unexpectedly contains isotope labels.")
        if any(atom.GetNumRadicalElectrons() > 0 for atom in canonical.GetAtoms()):
            raise ValueError("Canonical structure unexpectedly contains radical electrons.")
        if Chem.GetFormalCharge(canonical) != 0:
            raise ValueError("Canonical structure unexpectedly has nonzero net charge.")
        canonical_counts = _molecule_element_counts(canonical)
        if canonical_counts != original_counts:
            raise ValueError("Canonicalization changed the structure's elemental composition.")
        if multi_fragment_policy == "drop" and len(Chem.GetMolFrags(canonical)) != 1:
            raise ValueError("Canonicalization unexpectedly produced multiple fragments.")

        stage = "formula_output"
        formula = rdMolDescriptors.CalcMolFormula(canonical)
        if not isinstance(formula, str) or not formula:
            raise ValueError("Canonical molecular formula generation failed.")
        stage = "mass_output"
        exact_mass = float(rdMolDescriptors.CalcExactMolWt(canonical))
        if not np.isfinite(exact_mass) or exact_mass <= 0:
            raise ValueError("Canonical exact mass must be finite and positive.")
        stage = "smiles_output"
        canonical_smiles = Chem.MolToSmiles(canonical, canonical=True, isomericSmiles=True)
        if not canonical_smiles:
            raise ValueError("Canonical SMILES generation failed.")
        stage = "inchikey_output"
        inchikey = Chem.MolToInchiKey(canonical)
        key14 = inchikey.split("-")[0] if inchikey else ""
        if re.fullmatch(r"[A-Z]{14}", key14) is None:
            raise ValueError("Canonical InChIKey generation failed.")

        # Publish outputs together, only after every structure-level check.
        record.update(
            canonicalize_smiles=canonical_smiles,
            canonicalize_inchikey14=key14,
            canonicalize_molecular_formula=formula,
            canonicalize_exact_mass=exact_mass,
            element_counts=canonical_counts,
            status="needs_review" if incomplete else "ok",
            stage="tautomer_enumeration" if incomplete else None,
            error=fallback_message if incomplete else None,
        )
    except (ValueError, RuntimeError, TypeError, OverflowError) as exc:
        record.update(status="failed", stage=stage, error=f"{type(exc).__name__}: {exc}")
    return record


def _theoretical_precursor_from_structure(record: dict, adduct) -> tuple[str, float]:
    """Predict ion m/z from a neutral canonical structure and explicit adduct."""
    if record.get("status") not in {"ok", "needs_review"} or record.get("net_charge") != 0:
        raise ValueError("A successfully processed neutral structure is required.")
    mass = record.get("canonicalize_exact_mass")
    if isinstance(mass, bool) or not isinstance(mass, Real) or not np.isfinite(mass) or mass <= 0:
        raise ValueError("Canonical exact mass must be finite and positive.")
    counts = record.get("element_counts")
    atomic_masses = _atomic_masses()
    if not isinstance(counts, dict) or not counts or any(
        symbol not in atomic_masses or isinstance(count, bool)
        or not isinstance(count, Integral) or count <= 0
        for symbol, count in counts.items()
    ):
        raise ValueError("Canonical elemental composition must contain valid positive atom counts.")
    canonical_adduct = _canonicalize_adduct(adduct)
    if canonical_adduct is None:
        raise ValueError("Adduct is missing; theoretical precursor m/z cannot be calculated.")
    multimer, charge, changes = _parse_adduct_signature(canonical_adduct)
    ion_counts = {symbol: multimer * int(count) for symbol, count in counts.items()}
    for symbol, count in changes:
        ion_counts[symbol] = ion_counts.get(symbol, 0) + count
    negative = {symbol: count for symbol, count in ion_counts.items() if count < 0}
    if negative:
        raise ValueError(f"Adduct losses exceed the structure's available atoms: {negative}.")
    if not any(count > 0 for count in ion_counts.values()):
        raise ValueError("Adduct leaves no atoms in the predicted ion.")
    try:
        shift = sum(atomic_masses[symbol] * count for symbol, count in changes)
        ion_mass = multimer * float(mass) + shift - charge * ELECTRON_MASS_DA
        expected_mz = ion_mass / abs(charge)
    except (OverflowError, ValueError, ZeroDivisionError) as exc:
        raise ValueError("Theoretical precursor m/z exceeds the supported numeric range.") from exc
    if not np.isfinite(expected_mz) or expected_mz <= 0:
        raise ValueError("Theoretical precursor m/z must be finite and positive.")
    return canonical_adduct, float(expected_mz)


def canonicalize_all_libs_smiles(
    df_cleaned: pd.DataFrame,
    *,
    precursor_ppm_threshold: float = 10.0,
    mass_range: tuple[float, float] | None = (100.0, 1500.0),
    return_issues: bool = False,
    show_progress: bool = True,
    verbose: bool = True,
) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
    """Canonicalize structures, validate precursor m/z and retain spectrum rows.

    Parameters
    ----------
    df_cleaned : pandas.DataFrame
        Cleaned spectra with normalized_smiles, adduct and precursor_mz.
        Other columns, retained row order and original index labels are
        preserved, including duplicate labels. Each retained spectrum stays
        one row; distinct SMILES strings are cached only for computation.
    precursor_ppm_threshold : float, default 10.0
        Maximum absolute error in ppm, relative to calculated precursor m/z.
        Must be finite and nonnegative. Bounds are inclusive with a one-ULP
        outward allowance for floating-point rounding at the boundary.
    mass_range : tuple of float or None, default (100.0, 1500.0)
        Inclusive (minimum, maximum) canonical molecular exact mass in Da.
        Bounds must be finite and satisfy 0 <= minimum <= maximum. Filtering
        uses canonicalize_exact_mass, not precursor m/z or adduct ion mass,
        and runs before precursor validation. None disables this filter.
    return_issues : bool, default False
        Return only df_canonicalized by default. True additionally returns
        df_issues with each excluded row's original position/index, reason
        and available calculated values. Retained incomplete-enumeration
        rows are also recorded as warnings. Nothing is saved automatically.
    show_progress : bool, default True
        Display progress over input spectra. RDKit messages are suppressed
        within processing so they do not interrupt tqdm.
    verbose : bool, default True
        Print input/output counts and exclusions by reason. Counts are per
        spectrum, not per unique structure. Isotope/radical/charge/fragment
        counts may overlap; dropped_spectra counts each removed row once.

    Returns
    -------
    df_canonicalized : pandas.DataFrame
        Retained spectra with canonicalize_smiles, canonicalize_inchikey14,
        canonicalize_molecular_formula, canonicalize_exact_mass (Da), status,
        tautomer_status, num_tautomers, canonicalize_error, calculated_adduct,
        calculated_precursor_mz, calculated_precursor_error_da and
        calculated_precursor_error_ppm. Errors are signed: measured minus
        calculated. Existing molecular_formula, precursor_mz and
        precursor_error_ppm are not overwritten. status is 'ok' or
        'needs_review' for a successful incomplete-enumeration fallback.
        attrs['canonicalization_summary'] contains JSON-serializable counts.
    df_issues : pandas.DataFrame, optional
        Returned only when return_issues=True. Includes original row_position
        and row_index, raw input fields, stage/status and calculated fields.
        It is not stored in DataFrame attrs, so normal Parquet saving remains
        possible without serializing another DataFrame as metadata.

    Notes
    -----
    Requires RDKit 2026.03.3, matching this project's canonicalization rules.
    Before tautomer processing, remove explicitly isotope-labeled structures,
    radicals, nonzero total formal charge and disconnected multicomponent
    structures. Net-zero zwitterions are allowed. No salt stripping or charge
    neutralization is performed. Complete enumeration uses PickCanonical;
    incomplete enumeration explicitly calls Canonicalize on the original
    molecule, records the initial enumeration status and keeps successful
    fallback output as needs_review. Stereochemistry is then removed.

    Mass and formula are computed from the resulting canonical structure.
    Spectra below or above mass_range are removed and counted separately.
    For adduct [nM+/-formula]q, predicted m/z is
    (n * exact_mass + elemental_mass_shift - q * electron_mass) / abs(q).
    The composition is checked so losses cannot create negative atom counts.
    Invalid structures/adducts/precursors, processing failures and excessive
    precursor error are removed and counted. No spectrum normalization,
    fingerprint generation or spectrum grouping is performed.
    The peak arrays and the input DataFrame are not modified.
    """
    if not isinstance(df_cleaned, pd.DataFrame):
        raise TypeError("df_cleaned must be a pandas DataFrame.")
    if not df_cleaned.columns.is_unique:
        raise ValueError("DataFrame column names must be unique.")
    required = ["normalized_smiles", "adduct", "precursor_mz"]
    missing = [name for name in required if name not in df_cleaned]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")
    if isinstance(precursor_ppm_threshold, bool) or not isinstance(precursor_ppm_threshold, Real):
        raise TypeError("precursor_ppm_threshold must be a real number.")
    if not np.isfinite(precursor_ppm_threshold) or precursor_ppm_threshold < 0:
        raise ValueError("precursor_ppm_threshold must be finite and nonnegative.")
    if mass_range is not None:
        if not isinstance(mass_range, tuple) or len(mass_range) != 2:
            raise TypeError("mass_range must be a (minimum, maximum) tuple or None.")
        if any(isinstance(bound, bool) or not isinstance(bound, Real) for bound in mass_range):
            raise TypeError("mass_range bounds must be real numbers, not booleans.")
        if any(not np.isfinite(bound) for bound in mass_range):
            raise ValueError("mass_range bounds must be finite.")
        mass_range = tuple(float(bound) for bound in mass_range)
        if not 0 <= mass_range[0] <= mass_range[1]:
            raise ValueError("mass_range must satisfy 0 <= minimum <= maximum.")
    for name, value in (("return_issues", return_issues), ("show_progress", show_progress), ("verbose", verbose)):
        if not isinstance(value, bool):
            raise TypeError(f"{name} must be a boolean.")
    if rdBase.rdkitVersion != "2026.03.3":
        raise RuntimeError(f"RDKit 2026.03.3 is required; found {rdBase.rdkitVersion}.")

    structure_columns = [
        "canonicalize_smiles", "canonicalize_inchikey14",
        "canonicalize_molecular_formula", "canonicalize_exact_mass",
        "status", "tautomer_status", "num_tautomers", "canonicalize_error",
    ]
    calculated_columns = [
        "calculated_adduct", "calculated_precursor_mz",
        "calculated_precursor_error_da", "calculated_precursor_error_ppm",
    ]
    output_columns = structure_columns + calculated_columns
    issue_columns = _ISSUE_COLUMNS + required + output_columns + ["stage"]
    output_values = {name: [] for name in output_columns}
    issue_records, kept_positions = [], []
    removed_by_reason, issue_counts = Counter(), Counter()
    structure_cache = {}
    enumerator = rdMolStandardize.TautomerEnumerator()
    enumerator.SetReassignStereo(False)
    threshold = float(precursor_ppm_threshold)
    retained_needs_review = 0

    def record_issue(position, label, row, result, calculated, code, field, message, *, dropped, stage=None):
        issue_counts[code] += 1
        if dropped:
            removed_by_reason[code] += 1
        if not return_issues:
            return
        audit = {
            "row_position": position, "row_index": label,
            "ingest_lib": row.get("ingest_lib"), "field": field,
            "issue_code": code, "severity": "error" if dropped else "warning",
            "action": "drop_spectrum" if dropped else "keep_spectrum",
            "message": message,
            **{name: row[name] for name in required},
            **{name: result.get(name) for name in structure_columns},
            **calculated,
            "canonicalize_error": result.get("error"),
            "stage": stage or result.get("stage"),
        }
        if dropped and result.get("status") != "excluded":
            audit["status"] = "failed"
        issue_records.append(audit)

    columns = required + (["ingest_lib"] if "ingest_lib" in df_cleaned else [])
    rows = df_cleaned[columns].itertuples(index=True, name=None)
    with rdBase.BlockLogs(), tqdm(
        total=len(df_cleaned), desc="Canonicalize and check precursors",
        unit="spectrum", disable=not show_progress, leave=False,
    ) as progress:
        for position, values in enumerate(rows):
            progress.update(1)
            label, row = values[0], dict(zip(columns, values[1:]))
            smiles = row["normalized_smiles"]
            if isinstance(smiles, str):
                if smiles not in structure_cache:
                    structure_cache[smiles] = _canonicalize_structure_for_spectrum(
                        smiles, enumerator, multi_fragment_policy="drop",
                    )
                result = structure_cache[smiles]
            else:
                result = _canonicalize_structure_for_spectrum(
                    smiles, enumerator, multi_fragment_policy="drop",
                )
            calculated = dict.fromkeys(calculated_columns, np.nan)
            calculated["calculated_adduct"] = None
            if result["exclusions"]:
                for code in result["exclusions"]:
                    record_issue(position, label, row, result, calculated, code, "normalized_smiles", result["error"], dropped=True)
                continue
            if result["status"] not in {"ok", "needs_review"}:
                stage = result.get("stage")
                code = "invalid_smiles" if stage in {"input", "parse"} else (
                    "dummy_atom" if stage == "structure_checks" else "canonicalization_failed"
                )
                record_issue(position, label, row, result, calculated, code, "normalized_smiles", result.get("error"), dropped=True)
                continue

            if mass_range is not None:
                exact_mass = result["canonicalize_exact_mass"]
                minimum_mass, maximum_mass = mass_range
                if exact_mass < minimum_mass or exact_mass > maximum_mass:
                    code = (
                        "molecular_mass_below_minimum" if exact_mass < minimum_mass
                        else "molecular_mass_above_maximum"
                    )
                    record_issue(
                        position, label, row, result, calculated, code,
                        "canonicalize_exact_mass",
                        f"Canonical molecular exact mass {exact_mass:.12g} Da is outside "
                        f"the inclusive range [{minimum_mass:g}, {maximum_mass:g}] Da.",
                        dropped=True, stage="mass_range_validation",
                    )
                    continue

            try:
                canonical_adduct = _canonicalize_adduct(row["adduct"])
                if canonical_adduct is None:
                    raise ValueError("Adduct is missing; precursor m/z cannot be validated.")
                calculated["calculated_adduct"] = canonical_adduct
            except (TypeError, ValueError, OverflowError) as exc:
                record_issue(position, label, row, result, calculated, "invalid_adduct", "adduct", str(exc), dropped=True, stage="adduct_validation")
                continue
            try:
                _, expected_mz = _theoretical_precursor_from_structure(result, canonical_adduct)
                calculated["calculated_precursor_mz"] = expected_mz
            except (TypeError, ValueError, RuntimeError, OverflowError) as exc:
                record_issue(position, label, row, result, calculated, "incompatible_adduct", "adduct", str(exc), dropped=True, stage="precursor_calculation")
                continue
            observed_mz = row["precursor_mz"]
            if isinstance(observed_mz, bool) or not isinstance(observed_mz, Real) or not np.isfinite(observed_mz) or observed_mz <= 0:
                record_issue(position, label, row, result, calculated, "invalid_precursor", "precursor_mz", "Measured precursor_mz must be a finite positive number.", dropped=True, stage="precursor_validation")
                continue
            observed_mz = float(observed_mz)
            error_da = observed_mz - expected_mz
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                error_ppm = float(np.float64(error_da) / expected_mz * 1e6)
                lower = float(np.nextafter(np.float64(expected_mz) * (1 - threshold / 1e6), -np.inf))
                upper = float(np.nextafter(np.float64(expected_mz) * (1 + threshold / 1e6), np.inf))
            calculated.update(
                calculated_precursor_error_da=error_da,
                calculated_precursor_error_ppm=error_ppm,
            )
            if not np.isfinite(error_ppm) or observed_mz < lower or observed_mz > upper:
                record_issue(position, label, row, result, calculated, "precursor_error_above_threshold", "precursor_mz", f"Signed precursor error {error_ppm:.8g} ppm exceeds the absolute threshold of {threshold:g} ppm.", dropped=True, stage="precursor_validation")
                continue
            if result["status"] == "needs_review":
                retained_needs_review += 1
                record_issue(position, label, row, result, calculated, "tautomer_incomplete", "normalized_smiles", result["error"], dropped=False)
            kept_positions.append(position)
            for name in structure_columns:
                output_values[name].append(result.get("error") if name == "canonicalize_error" else result[name])
            for name in calculated_columns:
                output_values[name].append(calculated[name])

    df_canonicalized = df_cleaned.iloc[kept_positions].copy()
    numeric_columns = {
        "canonicalize_exact_mass", "calculated_precursor_mz",
        "calculated_precursor_error_da", "calculated_precursor_error_ppm",
    }
    for name, values in output_values.items():
        if name in numeric_columns:
            df_canonicalized[name] = np.asarray(values, dtype=np.float64)
        elif name == "num_tautomers":
            df_canonicalized[name] = pd.array(values, dtype="Int64")
        else:
            df_canonicalized[name] = _object_values(values)
    reason_order = [
        "isotope_structure", "radical_structure", "nonzero_net_charge",
        "multiple_fragments", "invalid_smiles", "dummy_atom",
        "canonicalization_failed", "molecular_mass_below_minimum",
        "molecular_mass_above_maximum", "invalid_adduct", "incompatible_adduct",
        "invalid_precursor", "precursor_error_above_threshold",
    ]
    summary = {
        "input_spectra": len(df_cleaned), "output_spectra": len(df_canonicalized),
        "dropped_spectra": len(df_cleaned) - len(df_canonicalized),
        "retained_needs_review": retained_needs_review,
        "unique_smiles_strings_processed": len(structure_cache),
        "removed_by_reason": {code: int(removed_by_reason[code]) for code in reason_order},
        "issue_counts": {code: int(count) for code, count in issue_counts.items()},
        "precursor_ppm_threshold": threshold, "rdkit_version": rdBase.rdkitVersion,
        "mass_range": list(mass_range) if mass_range is not None else None,
    }
    df_canonicalized.attrs["canonicalization_summary"] = summary
    if verbose:
        print(f"Canonicalization: input={summary['input_spectra']}, retained={summary['output_spectra']}, removed={summary['dropped_spectra']} spectra.")
        for code in reason_order:
            print(f"  {code}: {summary['removed_by_reason'][code]} removed spectra.")
        print(f"  retained_needs_review: {retained_needs_review} spectra; Canonicalize fallback used.")
        print("Structure exclusion categories may overlap; removed totals count each spectrum only once.")
    if return_issues:
        return df_canonicalized, pd.DataFrame(issue_records, columns=issue_columns)
    return df_canonicalized


def build_all_libs_fingerprints(
    df_canonicalized: pd.DataFrame,
    *,
    smiles_col: str = "canonicalize_smiles",
    show_progress: bool = True,
    verbose: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Attach packed Morgan fingerprints to individual canonicalized spectra.

    Parameters
    ----------
    df_canonicalized : pandas.DataFrame
        Cleaned, canonicalized spectrum rows. Requires only smiles_col;
        structure keys are optional and are never used to combine records.
        All input rows are considered, including status='needs_review'.
    smiles_col : str, default 'canonicalize_smiles'
        Column containing the already canonicalized SMILES strings. Strings
        are parsed and sanitized but are not canonicalized again. Both
        successes and failures are cached per distinct string for this call.
    show_progress : bool, default True
        Display progress over spectrum rows. RDKit messages are suppressed
        during processing so they do not interrupt tqdm.
    verbose : bool, default True
        Print spectrum input/output/drop counts and unique-string counts.

    Returns
    -------
    df_fingerprinted : pandas.DataFrame
        Successful input rows with a fingerprint column. Each cell is an
        immutable bytes object of exactly 256 bytes, encoding a 2048-bit
        binary Morgan fingerprint with numpy.packbits(bitorder='big').
        Radius is 2; chirality and count simulation are disabled.

        Original row order, index labels (including duplicates), status and
        all other columns are preserved. If fingerprint already exists,
        it is recomputed and replaced only in the returned copy. Each
        spectrum stays one row, even when keys or fingerprints are equal.
        attrs['fingerprint_config'] records encoding/generator settings and
        attrs['fingerprint_summary'] records JSON-serializable counts.
    df_issues : pandas.DataFrame
        One row per excluded spectrum, in input order. Contains original
        row_position and row_index, ingest_lib, field, issue_code, severity,
        action, message, smiles, canonicalize_inchikey14 and stage. Optional
        metadata is missing when absent from the input. Repeated failed
        strings have separate issue rows but are processed only once.
        Empty outputs retain their full column schemas.

    Notes
    -----
    Requires RDKit 2026.03.3, matching canonicalize_all_libs_smiles. Missing,
    empty, nonstring or unparseable SMILES and expected per-molecule RDKit
    failures are excluded, never replaced with an all-zero label. Setup
    errors, resource exhaustion and unexpected programming errors propagate.
    The input is not modified and no files are saved automatically.

    Packed bytes can be saved as a Parquet binary column. Before training,
    decode them with numpy.unpackbits(numpy.frombuffer(value, dtype=uint8),
    bitorder='big') to obtain 2048 binary values. spectrum_inputs performs
    this conversion only for the current model batch.
    """
    if not isinstance(df_canonicalized, pd.DataFrame):
        raise TypeError("df_canonicalized must be a pandas DataFrame.")
    if not df_canonicalized.columns.is_unique:
        raise ValueError("DataFrame column names must be unique.")
    if not isinstance(smiles_col, str) or not smiles_col.strip():
        raise TypeError("smiles_col must be a nonempty string.")
    if smiles_col not in df_canonicalized:
        raise KeyError(f"Missing required column: {smiles_col!r}")
    for name, value in (("show_progress", show_progress), ("verbose", verbose)):
        if not isinstance(value, bool):
            raise TypeError(f"{name} must be a boolean.")
    if rdBase.rdkitVersion != "2026.03.3":
        raise RuntimeError(f"RDKit 2026.03.3 is required; found {rdBase.rdkitVersion}.")

    # Match the existing Morgan label definition; make the storage explicit.
    fp_generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=2, fpSize=2048, includeChirality=False, countSimulation=False,
    )
    config = {
        "fingerprint_type": "Morgan", "radius": 2, "fp_size": 2048,
        "include_chirality": False, "count_simulation": False,
        "bitorder": "big", "storage": "packed_bytes", "packed_size_bytes": 256,
        "rdkit_version": rdBase.rdkitVersion, "smiles_column": smiles_col,
    }

    def fingerprint_one(smiles):
        stage = "input"
        try:
            if not isinstance(smiles, str) or not smiles.strip():
                raise ValueError("Canonical SMILES must be a nonempty string.")
            stage = "parse"
            molecule = Chem.MolFromSmiles(smiles)
            if molecule is None or molecule.GetNumAtoms() == 0:
                raise ValueError("Canonical SMILES could not be parsed as a molecule.")
            stage = "fingerprint_generation"
            bits = np.asarray(fp_generator.GetFingerprintAsNumPy(molecule))
            if bits.shape != (2048,) or bits.dtype.kind not in "buif" or not ((bits == 0) | (bits == 1)).all():
                raise ValueError("Morgan fingerprint must contain exactly 2048 binary values.")
            stage = "fingerprint_packing"
            packed = np.packbits(bits.astype(np.uint8, copy=False), bitorder="big").tobytes()
            if len(packed) != 256:
                raise ValueError("Packed Morgan fingerprint must contain exactly 256 bytes.")
            return packed, None, None, None
        except (ValueError, RuntimeError, TypeError, OverflowError) as exc:
            code = "invalid_smiles" if stage in {"input", "parse"} else "fingerprint_generation_failed"
            return None, code, stage, f"{type(exc).__name__}: {exc}"

    issue_columns = _ISSUE_COLUMNS + ["smiles", "canonicalize_inchikey14", "stage"]
    columns = list(dict.fromkeys(
        [smiles_col] + [name for name in ("ingest_lib", "canonicalize_inchikey14") if name in df_canonicalized]
    ))
    fp_cache, kept_positions, packed_values, issue_records = {}, [], [], []
    removed_by_reason = Counter()
    rows = df_canonicalized[columns].itertuples(index=True, name=None)
    with rdBase.BlockLogs(), tqdm(
        total=len(df_canonicalized), desc="Build packed fingerprints",
        unit="spectrum", disable=not show_progress, leave=False,
    ) as progress:
        for position, values in enumerate(rows):
            label, row = values[0], dict(zip(columns, values[1:]))
            smiles = row[smiles_col]
            if isinstance(smiles, str):
                if smiles not in fp_cache:
                    fp_cache[smiles] = fingerprint_one(smiles)
                packed, code, stage, message = fp_cache[smiles]
            else:
                packed, code, stage, message = fingerprint_one(smiles)
            if packed is None:
                removed_by_reason[code] += 1
                issue_records.append({
                    "row_position": position, "row_index": label,
                    "ingest_lib": row.get("ingest_lib"),
                    "field": smiles_col if code == "invalid_smiles" else "fingerprint",
                    "issue_code": code, "severity": "error", "action": "drop_spectrum",
                    "message": message, "smiles": smiles,
                    "canonicalize_inchikey14": row.get("canonicalize_inchikey14"),
                    "stage": stage,
                })
            else:
                kept_positions.append(position)
                packed_values.append(packed)
            progress.update(1)

    # Object storage preserves all binary bytes, including trailing zero bytes.
    df_fingerprinted = df_canonicalized.iloc[kept_positions].copy()
    df_fingerprinted["fingerprint"] = _object_values(packed_values)
    unique_successes = sum(result[0] is not None for result in fp_cache.values())
    summary = {
        "input_spectra": len(df_canonicalized), "output_spectra": len(df_fingerprinted),
        "dropped_spectra": len(df_canonicalized) - len(df_fingerprinted),
        "unique_smiles_strings_processed": len(fp_cache),
        "unique_smiles_succeeded": unique_successes,
        "unique_smiles_failed": len(fp_cache) - unique_successes,
        "removed_by_reason": {
            code: int(removed_by_reason[code])
            for code in ("invalid_smiles", "fingerprint_generation_failed")
        },
    }
    df_fingerprinted.attrs["fingerprint_config"] = config
    df_fingerprinted.attrs["fingerprint_summary"] = summary
    if verbose:
        print(f"Fingerprints: input={summary['input_spectra']}, retained={summary['output_spectra']}, removed={summary['dropped_spectra']} spectra.")
        print(f"  unique SMILES strings: {len(fp_cache)} processed, {unique_successes} successful, {summary['unique_smiles_failed']} failed.")
        for code, count in summary["removed_by_reason"].items():
            print(f"  {code}: {count} removed spectra.")
    return df_fingerprinted, pd.DataFrame(issue_records, columns=issue_columns)


def split_all_libs_by_structure(
    df_fingerprinted: pd.DataFrame,
    test_size: float = 0.05,
    *,
    seed: int = 42,
    key_col: str = "canonicalize_inchikey14",
    verbose: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split structures at random and globally shuffle both spectrum tables.

    Parameters
    ----------
    df_fingerprinted : pandas.DataFrame
        One labeled spectrum per row, normally returned by
        build_all_libs_fingerprints. Requires key_col and fingerprint. Every
        key must be a string of 14 uppercase ASCII letters; every fingerprint
        must be a bytes object of exactly 256 bytes. Invalid rows raise an
        error instead of being excluded. All other columns are preserved.
    test_size : float, default 0.05
        Fraction of distinct structure keys assigned to the local test set,
        not the fraction of spectrum rows. Must be finite and strictly
        between 0 and 1; booleans are rejected. The test structure count is
        ceil(number_of_structures * test_size), with at least one structure
        required in each partition. No automatic adjustment is made.
    seed : int, default 42
        Nonnegative integer random seed. Structure selection and the two
        complete row shuffles use separate local NumPy random streams.
        NumPy's global random state is not changed.
    key_col : str, default 'canonicalize_inchikey14'
        Structure grouping column. This default matches the preceding
        all-library canonicalization function. A different column must be
        selected explicitly; no column is renamed or chosen implicitly.
    verbose : bool, default True
        Print structure/spectrum counts and actual test fractions.

    Returns
    -------
    df_train, df_test : pandas.DataFrame
        Independently shuffled training and local test spectra. Every input
        row occurs in exactly one partition, and no structure key occurs in
        both. Original columns, values, index labels and index names are
        preserved. Duplicate index labels and MultiIndex are allowed.
        attrs['structure_split'] records JSON-serializable settings/counts
        and the partition name. No issue table or split mapping is returned.

    Notes
    -----
    Unique keys are sorted before random selection, so changing input row
    order does not change structure assignments for the same key set,
    test_size, seed and NumPy environment. Changing the seed or key set may
    change assignments. Row order is randomized across each entire output,
    not within small sequential buffers. Reordering the input may change
    output row order even when structure assignments remain identical.

    All spectra sharing a key stay together regardless of source, adduct,
    collision energy, status or fingerprint differences. There is no source
    stratification or guarantee of identical source proportions. Different
    spectrum counts per structure can make the test spectrum fraction differ
    from test_size. Fingerprints remain packed; their chemical correctness
    is not recalculated or checked against the structure key or SMILES.

    The input is not modified, and no files are saved automatically. Nested
    peak arrays are not deep-copied; this function never changes their values.
    Output index labels need not be disjoint when the input has duplicates;
    the separation guarantee applies to structure keys and row positions.
    """
    if not isinstance(df_fingerprinted, pd.DataFrame):
        raise TypeError("df_fingerprinted must be a pandas DataFrame.")
    if not df_fingerprinted.columns.is_unique:
        raise ValueError("DataFrame column names must be unique.")
    if not isinstance(key_col, str) or not key_col.strip():
        raise TypeError("key_col must be a nonempty string.")
    missing = [name for name in (key_col, "fingerprint") if name not in df_fingerprinted]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")
    if isinstance(test_size, bool) or not isinstance(test_size, Real):
        raise TypeError("test_size must be a real number, not a boolean.")
    if not np.isfinite(test_size) or not 0 < test_size < 1:
        raise ValueError("test_size must be finite and strictly between 0 and 1.")
    if isinstance(seed, bool) or not isinstance(seed, Integral):
        raise TypeError("seed must be a nonnegative integer, not a boolean.")
    if seed < 0:
        raise ValueError("seed must be nonnegative.")
    if not isinstance(verbose, bool):
        raise TypeError("verbose must be a boolean.")

    # Reject invalid inputs explicitly; splitting must not silently lose rows.
    keys = df_fingerprinted[key_col]
    valid_keys = keys.map(lambda value: isinstance(value, str) and re.fullmatch(r"[A-Z]{14}", value) is not None)
    invalid_positions = np.flatnonzero(~valid_keys.to_numpy(dtype=bool))
    if len(invalid_positions):
        raise ValueError(
            f"{key_col} must contain nonmissing 14-letter uppercase structure keys; "
            f"{len(invalid_positions)} invalid rows, first row positions: {invalid_positions[:5].tolist()}."
        )
    valid_fingerprints = df_fingerprinted["fingerprint"].map(
        lambda value: isinstance(value, bytes) and len(value) == 256
    )
    invalid_positions = np.flatnonzero(~valid_fingerprints.to_numpy(dtype=bool))
    if len(invalid_positions):
        raise ValueError(
            "fingerprint must contain packed bytes of length 256; "
            f"{len(invalid_positions)} invalid rows, first row positions: {invalid_positions[:5].tolist()}."
        )
    structure_keys = np.array(sorted(keys.unique()), dtype=object)
    n_structures = len(structure_keys)
    if n_structures < 2:
        raise ValueError("At least two distinct structures are required for a train/test split.")
    n_test = int(np.ceil(n_structures * float(test_size)))
    if n_test >= n_structures:
        raise ValueError("test_size leaves no training structures after rounding.")

    # Independent streams separate structure assignments from spectrum shuffles.
    structure_seed, train_seed, test_seed = np.random.SeedSequence(int(seed)).spawn(3)
    structure_rng = np.random.default_rng(structure_seed)
    selected_test_keys = structure_rng.permutation(structure_keys)[:n_test]
    is_test = keys.isin(selected_test_keys).to_numpy(dtype=bool)
    train_positions = np.random.default_rng(train_seed).permutation(np.flatnonzero(~is_test))
    test_positions = np.random.default_rng(test_seed).permutation(np.flatnonzero(is_test))
    df_train = df_fingerprinted.iloc[train_positions].copy()
    df_test = df_fingerprinted.iloc[test_positions].copy()

    # Check coverage and structure isolation on the actual returned partitions.
    train_keys = set(df_train[key_col].unique())
    test_keys = set(df_test[key_col].unique())
    if (
        train_keys & test_keys
        or train_keys | test_keys != set(structure_keys)
        or len(train_keys) != n_structures - n_test
        or len(test_keys) != n_test
        or len(df_train) + len(df_test) != len(df_fingerprinted)
    ):
        raise RuntimeError("Structure split failed coverage or train/test separation checks.")
    summary = {
        "key_col": key_col, "seed": int(seed), "test_size": float(test_size),
        "input_spectra": len(df_fingerprinted), "n_structures": n_structures,
        "train_structures": len(train_keys), "test_structures": len(test_keys),
        "train_spectra": len(df_train), "test_spectra": len(df_test),
        "test_structure_fraction": n_test / n_structures,
        "test_spectrum_fraction": len(df_test) / len(df_fingerprinted),
    }
    df_train.attrs["structure_split"] = {**summary, "partition": "train"}
    df_test.attrs["structure_split"] = {**summary, "partition": "test"}
    if verbose:
        print(f"Training set: {len(train_keys):,} structures, {len(df_train):,} spectra.")
        print(f"Local test set: {len(test_keys):,} structures, {len(df_test):,} spectra.")
        print(f"Test fractions: structures={summary['test_structure_fraction']:.2%}, spectra={summary['test_spectrum_fraction']:.2%}; seed={int(seed)}. Both partitions globally shuffled.")
    return df_train, df_test


def extra_cleaning(
    df: pd.DataFrame,
    *,
    show_progress: bool = False,
    verbose: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Apply additional resolution, adduct and collision-energy rules.

    Parameters
    ----------
    df : pandas.DataFrame
        Already cleaned, canonicalized and fingerprinted spectra. Requires
        is_low_resolution, adduct, instrument_type and collision_energy_ev.
        Resolution flags must be bool values, including numpy.bool_; missing
        flags, numeric flags and strings raise rather than being guessed.
        Optional collision_energy_orig supplies method text only; its numbers
        and collision_energy_orig_units are never used as energy values.
        Structure and fingerprint columns are preserved without recomputation
        and are not required for these metadata-only operations.
    show_progress : bool, default False
        Display a tqdm progress bar over input spectrum rows.
    verbose : bool, default True
        Print input/output/removal counts and retained-row modification counts.

    Returns
    -------
    df_extra_cleaned : pandas.DataFrame
        Retained input rows in original order, with only adduct and
        collision_energy_ev potentially changed. Original indices, including
        duplicates and MultiIndex, other columns and attrs are preserved.
        CID energy is set to scalar np.nan, never an empty list or zero.
    df_issues : pandas.DataFrame
        Original row_position/row_index, ingest_lib if available, field,
        issue_code, severity, action and message. Every matched exclusion,
        retained adduct rename and energy change is recorded. Explicit HCD
        overriding trap/CID evidence is recorded as a keep_spectrum exception.
        One spectrum can have several issue rows; issue count is not drop count.
    summary : dict
        Integer input_spectra, output_spectra and unique dropped_spectra, plus
        per-reason exclusion counts. Exclusion reasons are checked independently
        on all input rows and may overlap. Renames and collision-energy counts
        cover retained rows only. cid_spectra includes already-missing energies;
        collision_energy_cleared counts only nonmissing values changed to NaN.
        collision_energy_missing_normalized counts missing representations such
        as None or an empty list converted to NaN, excluding existing NaN.

    Notes
    -----
    Remove rows already marked is_low_resolution=True; resolution is not
    re-inferred from the instrument or peak precision. Remove all adducts with
    absolute charge greater than one, molecule count greater than one, and
    bare singly charged monomers [M]+/[M]-. Missing/unparseable adducts are
    removed and reported. Equivalent net elemental signatures are recognized.

    Only the ten spellings in _EXTRA_ADDUCT_SPELLINGS are standardized.
    Other parseable singly charged, non-bare monomers keep their input spelling.
    Elemental equivalence preserves charge and molecule count; mass equality
    is not used to merge annotations. Earlier adduct provenance is untouched.

    Energy precedence follows the requested dataset policy: explicit HCD text
    keeps the existing eV value, even on a trap or when CID is also mentioned.
    Otherwise explicit CID (including SORI CID) clears it on any instrument.
    With neither marker, ITFT, QIT-FT, IT-TOF/ITTOF, LTQ, literal ion-trap names
    and standalone IT/QIT/LIT clear it. Generic Orbitrap, Hybrid FT, QFT,
    Q-Exactive, other instruments and unknown names keep their existing value.
    These fallback names are a chosen policy, not proof of the activation mode.
    Missing energy is never filled from the original annotation.

    The input is not modified. No peak filtering, renormalization, grouping,
    mass/structure/fingerprint calculation, data split, training or file saving
    occurs. Nested peak arrays remain shared but are never edited here. Apply
    this function before fitting feature configuration/preparing training; an
    earlier prepared object must be rebuilt after changing these input rows.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")
    if not df.columns.is_unique:
        raise ValueError("DataFrame column names must be unique.")
    for name, value in (("show_progress", show_progress), ("verbose", verbose)):
        if not isinstance(value, bool):
            raise TypeError(f"{name} must be a boolean.")
    columns = ["is_low_resolution", "adduct", "instrument_type", "collision_energy_ev"]
    missing = [name for name in columns if name not in df]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")
    columns.extend(name for name in ("collision_energy_orig", "ingest_lib") if name in df)
    records, retained, adducts, energies = [], [], [], []
    counter_names = (
        "dropped_low_resolution", "dropped_multicharged_adduct",
        "dropped_multimer_adduct", "dropped_bare_molecular_ion", "dropped_invalid_adduct",
        "adduct_renamed", "retained_other_adduct", "retained_explicit_hcd",
        "hcd_exceptions", "cid_spectra", "collision_energy_cleared",
        "collision_energy_cleared_explicit_cid", "collision_energy_cleared_ion_trap",
        "collision_energy_already_missing", "collision_energy_missing_normalized",
    )
    counts = dict.fromkeys(counter_names, 0)

    def issue(position, row, field, code, action, message, severity="info"):
        records.append({
            "row_position": position, "row_index": df.index[position],
            "ingest_lib": row.get("ingest_lib"), "field": field, "issue_code": code,
            "severity": severity, "action": action, "message": message,
        })

    rows = df[columns].itertuples(index=False, name=None)
    with tqdm(total=len(df), desc="Extra cleaning", unit="spectrum",
              disable=not show_progress, dynamic_ncols=True, mininterval=0.5) as progress:
        for position, values in enumerate(rows):
            row = dict(zip(columns, values))
            flag = row["is_low_resolution"]
            if not isinstance(flag, (bool, np.bool_)):
                raise ValueError(f"is_low_resolution at row position {position} must be a nonmissing boolean.")
            drop = bool(flag)
            if flag:
                counts["dropped_low_resolution"] += 1
                issue(position, row, "is_low_resolution", "low_resolution", "drop_spectrum",
                      "Removed spectrum already marked is_low_resolution=True.")
            original_adduct = row["adduct"]
            try:
                if not isinstance(original_adduct, str) or _missing_metadata(original_adduct):
                    raise ValueError("A nonmissing parseable adduct string is required.")
                reasons, adduct = _extra_adduct_info(original_adduct)
            except (ValueError, TypeError, OverflowError) as exc:
                drop = True
                counts["dropped_invalid_adduct"] += 1
                issue(position, row, "adduct", "invalid_adduct", "drop_spectrum",
                      f"Cannot classify adduct {original_adduct!r}: {exc}", "warning")
            else:
                for reason in reasons:
                    drop = True
                    counts[f"dropped_{reason}"] += 1
                    issue(position, row, "adduct", reason, "drop_spectrum",
                          f"Removed adduct {original_adduct!r}: {reason}.")
            if drop:
                progress.update(1)
                continue

            if adduct != original_adduct:
                counts["adduct_renamed"] += 1
                issue(position, row, "adduct", "adduct_standardized", "rename_adduct",
                      f"Standardized equivalent adduct {original_adduct!r} to {adduct!r}.")
            counts["retained_other_adduct"] += int(adduct not in _EXTRA_ADDUCT_SPELLINGS)
            instrument = row["instrument_type"]
            original_energy = row.get("collision_energy_orig")
            rule, hcd_exception = _extra_collision_rule(
                instrument if isinstance(instrument, str) else "",
                original_energy if isinstance(original_energy, str) else "",
            )
            energy = row["collision_energy_ev"]
            if rule == "explicit_hcd":
                counts["retained_explicit_hcd"] += 1
                if hcd_exception:
                    counts["hcd_exceptions"] += 1
                    issue(position, row, "collision_energy_ev", "explicit_hcd_energy_retained", "keep_spectrum",
                          f"Explicit HCD in {original_energy!r} takes precedence over trap/CID evidence; existing eV value retained.")
            elif rule in {"explicit_cid", "ion_trap"}:
                counts["cid_spectra"] += 1
                empty_sequence = (
                    isinstance(energy, (list, tuple, np.ndarray))
                    and getattr(energy, "ndim", 1) > 0 and len(energy) == 0
                )
                was_missing = _missing_metadata(energy) or empty_sequence
                was_nan = isinstance(energy, (float, np.floating)) and np.isnan(energy)
                if was_missing:
                    counts["collision_energy_already_missing"] += 1
                    counts["collision_energy_missing_normalized"] += int(not was_nan)
                else:
                    counts["collision_energy_cleared"] += 1
                    counts[f"collision_energy_cleared_{rule}"] += 1
                if not was_nan:
                    issue(position, row, "collision_energy_ev", "cid_energy_set_missing", "set_missing",
                          f"Set collision_energy_ev={energy!r} to NaN by {rule}; instrument_type={instrument!r}, collision_energy_orig={original_energy!r}. Original numbers were not converted to eV.")
                energy = np.nan
            retained.append(position)
            adducts.append(adduct)
            energies.append(energy)
            progress.update(1)

    df_extra_cleaned = df.iloc[retained].copy()
    df_extra_cleaned["adduct"] = _object_values(adducts)
    df_extra_cleaned["collision_energy_ev"] = _object_values(energies)
    summary = {
        "input_spectra": len(df), "output_spectra": len(df_extra_cleaned),
        "dropped_spectra": len(df) - len(df_extra_cleaned), **counts,
    }
    if verbose:
        print(f"Input spectra: {summary['input_spectra']:,}; retained: {summary['output_spectra']:,}; removed: {summary['dropped_spectra']:,}.")
        for name in counter_names:
            print(f"{name}: {counts[name]:,}.")
        print("Exclusion reasons may overlap; removed totals count each spectrum once. Metadata modification counts cover retained spectra only.")
    return df_extra_cleaned, pd.DataFrame(records, columns=_ISSUE_COLUMNS), summary


def _prepare_coconut_parent(smiles, fragment_chooser, uncharger, *, smiles_parser=None) -> dict:
    """Remove isotope labels, select an organic parent and neutralize its charge.

    Explicit isotope hydrogens are retained during parsing, de-labeled and
    then removed normally. Net-zero zwitterions are not uncharged. Radical
    and dummy atoms anywhere in the input are rejected, including fragments
    that would otherwise be discarded. An optional parser must return a private
    molecule with removeHs=False so isotope/map removal cannot mutate a cache.
    """
    result = {"parent_smiles": None, "events": [], "code": None, "stage": None, "error": None}
    stage = "input"
    try:
        if not isinstance(smiles, str) or not smiles.strip():
            raise ValueError("canonical_smiles must be a nonempty string.")
        stage = "parse"
        parameters = Chem.SmilesParserParams()
        parameters.removeHs = False
        parse = Chem.MolFromSmiles if smiles_parser is None else smiles_parser
        molecule = parse(smiles, parameters)
        if molecule is None or molecule.GetNumAtoms() == 0:
            raise ValueError("canonical_smiles could not be parsed as a nonempty molecule.")
        stage = "structure_checks"
        atoms = tuple(molecule.GetAtoms())
        if any(atom.GetAtomicNum() == 0 for atom in atoms):
            result["code"] = "dummy_atom"
            raise ValueError("Structures with unspecified/dummy atoms are excluded.")
        if any(atom.GetNumRadicalElectrons() for atom in atoms):
            result["code"] = "radical_structure"
            raise ValueError("Structures containing radical electrons are excluded.")

        stage = "remove_isotopes"
        isotopes = sum(atom.GetIsotope() != 0 for atom in atoms)
        atom_maps = sum(atom.GetAtomMapNum() != 0 for atom in atoms)
        for atom in atoms:
            if atom.GetIsotope():
                atom.SetIsotope(0)
            if atom.GetAtomMapNum():
                atom.SetAtomMapNum(0)
        if isotopes:
            result["events"].append(("isotope_labels_removed", f"Removed {isotopes} isotope labels; retained the unlabeled structure."))
        if atom_maps:
            result["events"].append(("atom_maps_removed", f"Removed {atom_maps} atom-map labels before canonicalization."))
        stage = "remove_hydrogens"
        molecule = Chem.RemoveHs(molecule)

        stage = "fragment_selection"
        fragments = Chem.GetMolFrags(molecule, asMols=True, sanitizeFrags=True)
        if len(fragments) > 1:
            if not any(atom.GetAtomicNum() == 6 for fragment in fragments for atom in fragment.GetAtoms()):
                result["code"] = "no_organic_fragment"
                raise ValueError("Multifragment structure has no carbon-containing organic parent.")
            molecule = fragment_chooser.choose(molecule)
            result["events"].append(("fragments_removed", f"Selected the largest carbon-containing fragment by heavy-atom count from {len(fragments)} fragments."))
        if len(Chem.GetMolFrags(molecule)) != 1:
            result["code"] = "multiple_fragments"
            raise ValueError("Parent selection did not produce exactly one fragment.")

        stage = "charge_neutralization"
        charge = int(Chem.GetFormalCharge(molecule))
        if charge:
            molecule = uncharger.uncharge(molecule)
            Chem.SanitizeMol(molecule)
            remaining = int(Chem.GetFormalCharge(molecule))
            if remaining:
                result["code"] = "nonzero_net_charge"
                raise ValueError(f"Parent remains charged after protonation/deprotonation: {charge:+d} -> {remaining:+d}.")
            result["events"].append(("charge_neutralized", f"Neutralized parent formal charge {charge:+d} -> 0 by protonation/deprotonation."))
        if len(Chem.GetMolFrags(molecule)) != 1:
            result["code"] = "multiple_fragments"
            raise ValueError("Neutralization produced multiple fragments.")
        stage = "parent_output"
        parent_smiles = Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)
        if not parent_smiles:
            raise ValueError("Parent SMILES generation failed.")
        result["parent_smiles"] = parent_smiles
    except (ValueError, RuntimeError, TypeError, OverflowError) as exc:
        result.update(
            code=result["code"] or ("invalid_smiles" if stage in {"input", "parse"} else "parent_processing_failed"),
            stage=stage, error=f"{type(exc).__name__}: {exc}",
        )
    return result


def coconut_processing(
    df: pd.DataFrame,
    *,
    mass_range: tuple[float, float] | None = (100.0, 1500.0),
    show_progress: bool = True,
    verbose: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Prepare COCONUT candidate structures and merge identical label variants.

    Parameters
    ----------
    df : pandas.DataFrame
        COCONUT CSV Lite rows containing id, identifier, canonical_smiles and
        standard_inchi_key. These four source columns are retained verbatim
        from each representative row; other input columns are discarded.
        The original InChIKey is provenance only, never a calculated label.
    mass_range : tuple of float or None, default (100.0, 1500.0)
        Inclusive minimum/maximum neutral-parent exact mass in Da, after
        isotope removal, fragment selection, neutralization and tautomer
        canonicalization. Finite bounds must satisfy 0 <= minimum <= maximum.
        None disables mass filtering. Source molecular_weight is not used.
    show_progress : bool, default True
        Show structure and fingerprint progress. Processing uses local RDKit
        log suppression so messages do not interrupt the progress bars.
    verbose : bool, default True
        Print input/output counts, filtered rows, merged rows, exclusions and
        structure-key conflicts. Counts refer to source rows unless stated.

    Returns
    -------
    df_processed : pandas.DataFrame
        Four representative source columns, plus canonicalize_smiles,
        canonicalize_inchikey14, canonicalize_exact_mass, status,
        tautomer_status, num_tautomers, fingerprint, source_records and
        source_count. The fingerprint is immutable bytes of length 256,
        packing Morgan radius=2, 2048 binary bits, no chirality/count
        simulation, with bitorder='big'. All labels derive from the same
        processed structure. Original source SMILES/InChIKey are unchanged.

        Merge only identical (calculated key, packed fingerprint, exact mass)
        tuples. Distinct fingerprint OR mass variants of one key survive.
        Within a merged group, choose the lexicographically smallest
        (processed SMILES, source SMILES), breaking ties by source row position.
        Source columns/index come from that representative. Groups retain
        first-appearance order. source_records is an aligned list of dictionaries
        with the four source fields and original row_position for every member,
        including repeats. source_count is the length of that list.

        status is needs_review if any member required incomplete-enumeration
        fallback; tautomer_status/num_tautomers describe the representative.
        attrs['coconut_processing_summary'] and attrs['fingerprint_config']
        contain JSON-serializable counts and generator/storage settings.
    df_issues : pandas.DataFrame
        Original row_position/index and source fields, field, issue_code,
        severity, action, message, stage and available calculated structure
        fields. Actions are drop_structure, transform_structure,
        keep_structure or merge_structure. All mass-conflicting source rows
        are reported; fingerprint variants are retained and reported too.
        A source row may have several records. Empty outputs keep their schema.

    Notes
    -----
    Requires RDKit 2026.03.3. Canonical SMILES is not evidence that isotope,
    stereo, charge or tautomer processing has already been performed.
    Isotope labels are erased, not used to delete the molecule. Explicit D/T
    becomes ordinary hydrogen and is removed normally. Atom maps are erased.
    Radical/dummy-containing inputs are excluded before fragment selection.
    For multifragment molecules, select the largest carbon-containing fragment
    by heavy-atom count using RDKit's deterministic tie-breaking; reject inputs
    with no carbon-containing fragment. Carbon-containing is RDKit's organic
    heuristic, not a separate chemical classification or curated salt list.

    Both single- and multifragment charged parents undergo protonation-only
    Uncharger(canonicalOrder=True, force=False, protonationOnly=True). Residual
    charge is excluded; net-zero zwitterions are not additionally uncharged.
    Then reuse the spectrum-label tautomer rules: Enumerate/PickCanonical;
    unfinished enumeration falls back to Canonicalize and is retained for
    review. Remove stereochemistry after tautomer selection. No precursor,
    adduct, spectra, model or training data are required.

    Raw SMILES and processed-parent results are cached within this call;
    packed fingerprints are computed once per distinct final SMILES by
    build_all_libs_fingerprints. An additional single-entry parse cache reuses
    only identical SMILES with identical parser settings, returning private
    molecules. Atom order, tautomer processing and mass-filter order are
    unchanged. Source merging reads columns without constructing whole rows.
    Unexpected/resource errors propagate.
    No input table is mutated, no files are written and no model is run.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")
    if not df.columns.is_unique:
        raise ValueError("DataFrame column names must be unique.")
    source_columns = ["id", "identifier", "canonical_smiles", "standard_inchi_key"]
    missing = [name for name in source_columns if name not in df]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")
    if mass_range is not None:
        if not isinstance(mass_range, tuple) or len(mass_range) != 2:
            raise TypeError("mass_range must be a (minimum, maximum) tuple or None.")
        if any(isinstance(bound, bool) or not isinstance(bound, Real) for bound in mass_range):
            raise TypeError("mass_range bounds must be real numbers, not booleans.")
        if any(not np.isfinite(bound) for bound in mass_range):
            raise ValueError("mass_range bounds must be finite.")
        mass_range = tuple(float(bound) for bound in mass_range)
        if not 0 <= mass_range[0] <= mass_range[1]:
            raise ValueError("mass_range must satisfy 0 <= minimum <= maximum.")
    for name, value in (("show_progress", show_progress), ("verbose", verbose)):
        if not isinstance(value, bool):
            raise TypeError(f"{name} must be a boolean.")
    if rdBase.rdkitVersion != "2026.03.3":
        raise RuntimeError(f"RDKit 2026.03.3 is required; found {rdBase.rdkitVersion}.")

    labels = ["canonicalize_smiles", "canonicalize_inchikey14", "canonicalize_exact_mass",
              "status", "tautomer_status", "num_tautomers"]
    issue_columns = ["row_position", "row_index", *source_columns, "field", "issue_code",
                     "severity", "action", "message", "stage", *labels]
    kept, values, issues = [], {name: [] for name in labels}, []
    raw_cache, parent_cache = {}, {}
    removed, changes = Counter(), Counter()
    enumerator = rdMolStandardize.TautomerEnumerator()
    enumerator.SetReassignStereo(False)
    parameters = rdMolStandardize.CleanupParameters()
    parameters.preferOrganic = True
    parameters.largestFragmentChooserUseAtomCount = True
    parameters.largestFragmentChooserCountHeavyAtomsOnly = True
    chooser = rdMolStandardize.LargestFragmentChooser(parameters)
    uncharger = rdMolStandardize.Uncharger(canonicalOrder=True, force=False, protonationOnly=True)

    # Both callers use fresh default parser parameters with removeHs=False.
    # Keeping only the last parse bounds Mol storage independently of row count.
    # Exact text equality also preserves atom order for incomplete enumeration.
    parsed_smiles, parsed_molecule = None, None

    def parse_smiles(smiles, parser_parameters):
        nonlocal parsed_smiles, parsed_molecule
        if smiles != parsed_smiles:
            molecule = Chem.MolFromSmiles(smiles, parser_parameters)
            parsed_smiles, parsed_molecule = smiles, molecule
        return None if parsed_molecule is None else Chem.Mol(parsed_molecule)

    def issue(position, code, field, message, *, action, result=None, stage=None, severity=None):
        row = df.iloc[position]
        issues.append({
            "row_position": position, "row_index": df.index[position],
            **{name: row[name] for name in source_columns},
            "field": field, "issue_code": code, "severity": severity or ("error" if action == "drop_structure" else "warning"),
            "action": action, "message": message, "stage": stage,
            **{name: result.get(name) if result is not None else None for name in labels},
        })
        if action == "drop_structure":
            removed[code] += 1

    with rdBase.BlockLogs(), tqdm(
        total=len(df), desc="Prepare COCONUT structures", unit="row",
        disable=not show_progress, leave=False,
    ) as progress:
        for position, smiles in enumerate(df["canonical_smiles"]):
            progress.update(1)
            if isinstance(smiles, str):
                if smiles not in raw_cache:
                    raw_cache[smiles] = _prepare_coconut_parent(
                        smiles, chooser, uncharger, smiles_parser=parse_smiles,
                    )
                parent = raw_cache[smiles]
            else:
                parent = _prepare_coconut_parent(smiles, chooser, uncharger, smiles_parser=parse_smiles)
            if parent["code"]:
                issue(position, parent["code"], "canonical_smiles", parent["error"],
                      action="drop_structure", stage=parent["stage"])
                continue
            for code, message in parent["events"]:
                changes[code] += 1
                issue(position, code, "canonical_smiles", message, action="transform_structure", stage="parent_preparation", severity="info")
            parent_smiles = parent["parent_smiles"]
            if parent_smiles not in parent_cache:
                parent_cache[parent_smiles] = _canonicalize_structure_for_spectrum(
                    parent_smiles, enumerator, multi_fragment_policy="drop", smiles_parser=parse_smiles,
                )
            result = parent_cache[parent_smiles]
            if result["exclusions"]:
                for code in result["exclusions"]:
                    issue(position, code, "canonical_smiles", result["error"],
                          action="drop_structure", result=result, stage=result["stage"])
                continue
            if result["status"] not in {"ok", "needs_review"}:
                issue(position, "canonicalization_failed", "canonical_smiles", result["error"],
                      action="drop_structure", result=result, stage=result["stage"])
                continue
            mass = result["canonicalize_exact_mass"]
            if mass_range is not None and not mass_range[0] <= mass <= mass_range[1]:
                code = "molecular_mass_below_minimum" if mass < mass_range[0] else "molecular_mass_above_maximum"
                issue(position, code, "canonicalize_exact_mass",
                      f"Processed neutral exact mass {mass:.12g} Da is outside the inclusive range {mass_range} Da.",
                      action="drop_structure", result=result, stage="mass_range_validation")
                continue
            if result["status"] == "needs_review":
                issue(position, "tautomer_incomplete", "canonical_smiles", result["error"],
                      action="keep_structure", result=result, stage="tautomer_enumeration")
            kept.append(position)
            for name in labels:
                values[name].append(result[name])

    structures = df.iloc[kept][source_columns].copy()
    for name, column in values.items():
        if name == "canonicalize_exact_mass":
            structures[name] = np.asarray(column, dtype=np.float64)
        elif name == "num_tautomers":
            structures[name] = pd.array(column, dtype="Int64")
        else:
            structures[name] = _object_values(column)
    # A positional column survives filtering even when source index labels repeat.
    structures["_coconut_row_position"] = np.asarray(kept, dtype=np.int64)
    fingerprinted, fingerprint_issues = build_all_libs_fingerprints(
        structures, show_progress=show_progress, verbose=False,
    )
    for record in fingerprint_issues.to_dict("records"):
        before_position = int(record["row_position"])
        position = kept[before_position]
        issue(position, record["issue_code"], record["field"], record["message"],
              action="drop_structure", result=structures.iloc[before_position], stage=record["stage"])

    # Column views avoid repeated iloc -> Series construction during grouping.
    # Keep source dtypes in the DataFrame; normalize scalars only in provenance.
    columns = {name: fingerprinted[name].array for name in fingerprinted.columns}
    source_positions = columns["_coconut_row_position"]

    def structure_labels(position):
        return {name: columns[name][position] for name in labels}

    groups, key_variants = {}, {}
    for position, (key, packed, mass) in enumerate(zip(
        columns["canonicalize_inchikey14"], columns["fingerprint"], columns["canonicalize_exact_mass"],
    )):
        groups.setdefault((key, packed, mass), []).append(position)
        variants = key_variants.setdefault(key, {"masses": set(), "fingerprints": set(), "positions": []})
        variants["masses"].add(mass)
        variants["fingerprints"].add(packed)
        variants["positions"].append(position)
    mass_conflicts = fingerprint_variants = 0
    for variants in key_variants.values():
        mass_conflict = len(variants["masses"]) > 1
        fingerprint_variant = len(variants["fingerprints"]) > 1
        mass_conflicts += int(mass_conflict)
        fingerprint_variants += int(fingerprint_variant)
        if not (mass_conflict or fingerprint_variant):
            continue
        for index in variants["positions"]:
            row = structure_labels(index)
            position = int(source_positions[index])
            if mass_conflict:
                issue(position, "structure_mass_conflict", "canonicalize_exact_mass",
                      f"This InChIKey14 has {len(variants['masses'])} distinct exact masses; every mass variant is retained.",
                      action="keep_structure", result=row, stage="variant_grouping")
            if fingerprint_variant:
                issue(position, "structure_fingerprint_variants", "fingerprint",
                      f"This InChIKey14 has {len(variants['fingerprints'])} distinct fingerprints; every label variant is retained.",
                      action="keep_structure", result=row, stage="variant_grouping")

    representatives, sources, statuses = [], [], []
    merged_rows = 0
    for members in groups.values():
        representative = members[0] if len(members) == 1 else min(members, key=lambda i: (
            columns["canonicalize_smiles"][i], columns["canonical_smiles"][i], int(source_positions[i]),
        ))
        representatives.append(representative)
        source_records = []
        needs_review = False
        for index in members:
            position = int(source_positions[index])
            source = {name: columns[name][index] for name in source_columns}
            source = {name: (value.item() if isinstance(value, np.generic) else None if value is pd.NA else value)
                      for name, value in source.items()}
            source_records.append({"row_position": position, **source})
            needs_review |= columns["status"][index] == "needs_review"
            if index != representative:
                merged_rows += 1
                destination = int(source_positions[representative])
                issue(position, "duplicate_structure_merged", "canonicalize_inchikey14",
                      f"Merged identical key/fingerprint/mass into the representative from original row_position={destination}; provenance is retained in source_records.",
                      action="merge_structure", result=structure_labels(index), stage="variant_grouping", severity="info")
        sources.append(source_records)
        statuses.append("needs_review" if needs_review else "ok")
    df_processed = fingerprinted.iloc[representatives].drop(columns="_coconut_row_position").copy()
    df_processed["status"] = _object_values(statuses)
    df_processed["source_records"] = _object_values(sources)
    df_processed["source_count"] = np.asarray([len(items) for items in sources], dtype=np.int64)
    fingerprint_summary = df_processed.attrs.pop("fingerprint_summary")
    summary = {
        "input_rows": len(df), "output_rows": len(df_processed),
        "dropped_rows": len(df) - len(fingerprinted), "merged_rows": merged_rows,
        "retained_source_rows": len(fingerprinted), "retained_needs_review": statuses.count("needs_review"),
        "unique_smiles_strings_processed": len(raw_cache), "unique_parent_smiles_processed": len(parent_cache),
        "unique_fingerprint_smiles_processed": fingerprint_summary["unique_smiles_strings_processed"],
        "removed_by_reason": dict(removed), "transformations_by_reason": dict(changes),
        "mass_conflict_keys": mass_conflicts, "fingerprint_variant_keys": fingerprint_variants,
        "mass_range": list(mass_range) if mass_range is not None else None,
        "deduplication_key": ["canonicalize_inchikey14", "fingerprint", "canonicalize_exact_mass"],
        "rdkit_version": rdBase.rdkitVersion,
    }
    df_processed.attrs["coconut_processing_summary"] = summary
    df_issues = pd.DataFrame(issues, columns=issue_columns)
    if not df_issues.empty:
        df_issues = df_issues.sort_values("row_position", kind="stable").reset_index(drop=True)
    if verbose:
        print(f"COCONUT: input={len(df):,}, retained={len(df_processed):,}, filtered={summary['dropped_rows']:,}, merged={merged_rows:,} rows.")
        for code, count in removed.items():
            print(f"  {code}: {count:,} removed rows.")
        print(f"  retained_needs_review: {summary['retained_needs_review']:,} candidate variants.")
        print(f"  mass_conflict_keys: {mass_conflicts:,}; fingerprint_variant_keys: {fingerprint_variants:,}.")
        print("Filtered rows and merged duplicates are separate counts; all merged source records are retained.")
    return df_processed, df_issues


def merge_candidate_structures(
    df_coconut: pd.DataFrame,
    df_extra_cleaned: pd.DataFrame,
    *,
    show_progress: bool = True,
    verbose: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Merge processed COCONUT and official-library structure candidates.

    Parameters
    ----------
    df_coconut : pandas.DataFrame
        Already processed COCONUT candidates, normally from coconut_processing.
        Requires canonicalize_smiles, canonicalize_inchikey14,
        canonicalize_exact_mass and a packed fingerprint. If source_records
        and source_count exist, both are required and the complete historical
        source list is retained. Lists read back as one-dimensional NumPy
        arrays are accepted. Without those columns, each row is one source;
        optional id/identifier/canonical_smiles/standard_inchi_key are retained.
    df_extra_cleaned : pandas.DataFrame
        Official spectra after cleaning, canonicalization and fingerprinting.
        Requires the same four label columns plus a nonempty ingest_lib.
        Peak arrays and measurement conditions are not copied into candidates.
    show_progress : bool, default True
        Display progress over the two input tables.
    verbose : bool, default True
        Print retained/skipped input-row and output-candidate counts.

    Returns
    -------
    df_candidates : pandas.DataFrame
        Six columns: canonicalize_smiles, canonicalize_inchikey14,
        canonicalize_exact_mass, fingerprint, coconut_sources, official_sources.
        Merge only exactly equal (key, fingerprint bytes, exact mass) tuples;
        no rounding or ppm tolerance is applied. Keep the lexicographically
        smallest processed SMILES within each group. Groups follow first
        appearance, processing COCONUT before official rows, with a new RangeIndex.

        coconut_sources contains a new dictionary for every original source,
        including repeats. input_row_position/index refer to df_coconut;
        row_position refers to the original CSV when historical sources exist.
        The four original source fields are retained as nullable text, including
        id, to keep Parquet types consistent. Input index labels are display
        strings; integer row positions provide unambiguous lookup.

        official_sources contains one dictionary per ingest_lib, with aligned
        row_positions and row_indices lists. Retrieve spectra with
        df_extra_cleaned.iloc[row_positions]. No source of a given type is [].
        Position references require the same input tables in the same order.
        attrs['candidate_merge_summary'] records counts and unverified configs.
    df_issues : pandas.DataFrame
        Row-level invalid labels or provenance are skipped and reported with
        input_table, row_position, row_index (text), field, issue_code,
        severity, action and message. A damaged historical source list excludes
        its entire input candidate. A row may have several issues but counts
        as one skipped row. Invalid rows never contribute sources or labels.

    Notes
    -----
    Validate DataFrame schemas and any supplied fingerprint_config before
    processing. Supplied configurations must describe Morgan radius=2,
    2048 bits, no chirality/count simulation, packed big-endian bytes and
    RDKit 2026.03.3. Missing configuration is allowed and reported in attrs;
    output fingerprint_config is set only when every nonempty input is verified.
    Schema/configuration mistakes raise; row-level data problems enter issues.

    SMILES are checked for nonempty text, keys for 14 uppercase letters, mass
    for finite positive float64-compatible values, and fingerprints for bytes
    of length 256. Chemistry, masses and fingerprints are not recomputed or
    cross-validated. Existing needs_review candidates remain eligible. Input
    tables and nested source records are not modified. No files are saved.
    """
    for name, value in (("show_progress", show_progress), ("verbose", verbose)):
        if not isinstance(value, bool):
            raise TypeError(f"{name} must be a boolean.")
    label_columns = [
        "canonicalize_smiles", "canonicalize_inchikey14", "canonicalize_exact_mass", "fingerprint",
    ]
    original_fields = ["id", "identifier", "canonical_smiles", "standard_inchi_key"]
    expected_config = {
        "fingerprint_type": "Morgan", "radius": 2, "fp_size": 2048,
        "include_chirality": False, "count_simulation": False,
        "bitorder": "big", "storage": "packed_bytes", "packed_size_bytes": 256,
        "rdkit_version": "2026.03.3", "smiles_column": "canonicalize_smiles",
    }
    tables = (("df_coconut", df_coconut), ("df_extra_cleaned", df_extra_cleaned))
    unverified = []
    for name, frame in tables:
        if not isinstance(frame, pd.DataFrame):
            raise TypeError(f"{name} must be a pandas DataFrame.")
        if not frame.columns.is_unique:
            raise ValueError(f"{name} column names must be unique.")
        required = label_columns + (["ingest_lib"] if name == "df_extra_cleaned" else [])
        missing = [column for column in required if column not in frame]
        if missing:
            raise KeyError(f"{name} is missing required columns: {missing}.")
        if name == "df_coconut" and (("source_records" in frame) != ("source_count" in frame)):
            raise KeyError("df_coconut must supply both source_records and source_count, or neither.")
        config = frame.attrs.get("fingerprint_config")
        if config is not None:
            if not isinstance(config, Mapping) or any(config.get(key) != value for key, value in expected_config.items()):
                raise ValueError(f"{name} fingerprint_config is incompatible with the project's packed Morgan labels.")
        elif len(frame):
            unverified.append(name)

    def source_text(value, *, identifier=False):
        if value is None or value is pd.NA or value is pd.NaT:
            return None
        if isinstance(value, str):
            return value
        if identifier and isinstance(value, Integral) and not isinstance(value, (bool, np.bool_)):
            return str(int(value))
        if isinstance(value, Real) and not isinstance(value, (bool, np.bool_)):
            if np.isnan(value):
                return None
            if identifier and np.isfinite(value):
                return str(value.item() if isinstance(value, np.generic) else value)
        raise ValueError("Source text must be a string or missing; id also accepts finite numeric identifiers.")

    issue_columns = ["input_table", "row_position", "row_index", "field", "issue_code", "severity", "action", "message"]
    issues, groups = [], {}
    retained, skipped = Counter(), Counter()
    coconut_source_count = 0
    for table_name, frame in tables:
        is_coconut = table_name == "df_coconut"
        historical = is_coconut and "source_records" in frame
        extras = (["source_records", "source_count"] if historical else
                  [name for name in original_fields if name in frame]) if is_coconut else ["ingest_lib"]
        read_columns = label_columns + extras
        rows = zip(*(frame[name].array for name in read_columns))
        with tqdm(total=len(frame), desc=f"Merge {table_name}", unit="row", disable=not show_progress, leave=False) as progress:
            for position, values in enumerate(rows):
                row = dict(zip(read_columns, values))
                index_text = str(frame.index[position])
                bad = False

                def issue(field, code, message):
                    nonlocal bad
                    bad = True
                    issues.append({
                        "input_table": table_name, "row_position": position, "row_index": index_text,
                        "field": field, "issue_code": code, "severity": "error", "action": "drop_row", "message": message,
                    })

                smiles, key = row["canonicalize_smiles"], row["canonicalize_inchikey14"]
                mass, packed = row["canonicalize_exact_mass"], row["fingerprint"]
                if not isinstance(smiles, str) or not smiles.strip():
                    issue("canonicalize_smiles", "invalid_smiles", "Processed SMILES must be nonempty text.")
                if not isinstance(key, str) or re.fullmatch(r"[A-Z]{14}", key) is None:
                    issue("canonicalize_inchikey14", "invalid_structure_key", "Structure key must contain exactly 14 uppercase letters.")
                try:
                    if isinstance(mass, (bool, np.bool_)) or not isinstance(mass, Real):
                        raise ValueError("Exact mass must be a real number, not a boolean or string.")
                    converted_mass = float(mass)
                    if not np.isfinite(converted_mass) or converted_mass <= 0 or converted_mass != mass:
                        raise ValueError("Exact mass must be finite, positive and representable as float64 without changing its value.")
                    mass = converted_mass
                except (ValueError, TypeError, OverflowError) as exc:
                    issue("canonicalize_exact_mass", "invalid_exact_mass", str(exc))
                if not isinstance(packed, bytes) or len(packed) != 256:
                    issue("fingerprint", "invalid_fingerprint", "Fingerprint must be immutable packed bytes of length 256.")

                sources = []
                if is_coconut:
                    records = row["source_records"] if historical else [{
                        "row_position": position, **{name: row.get(name) for name in original_fields},
                    }]
                    records_valid = isinstance(records, (list, np.ndarray)) and (not isinstance(records, np.ndarray) or records.ndim == 1)
                    if not records_valid or len(records) == 0:
                        issue("source_records", "invalid_source_records", "COCONUT sources must be a nonempty list or one-dimensional array of records.")
                    if historical:
                        count = row["source_count"]
                        if isinstance(count, (bool, np.bool_)) or not isinstance(count, Integral) or count <= 0 or (records_valid and count != len(records)):
                            issue("source_count", "invalid_source_count", "source_count must be a positive integer equal to the historical source-list length.")
                    if records_valid:
                        try:
                            for record in records:
                                if not isinstance(record, Mapping) or any(name not in record for name in ["row_position", *original_fields]):
                                    raise ValueError("Each historical source needs row_position, id, identifier, canonical_smiles and standard_inchi_key.")
                                original_position = record["row_position"]
                                if isinstance(original_position, (bool, np.bool_)) or not isinstance(original_position, Integral) or original_position < 0:
                                    raise ValueError("Historical row_position must be a nonnegative integer.")
                                sources.append({
                                    "input_row_position": position, "input_row_index": index_text,
                                    "row_position": int(original_position),
                                    **{name: source_text(record[name], identifier=name == "id") for name in original_fields},
                                })
                        except (ValueError, TypeError, OverflowError) as exc:
                            issue("source_records", "invalid_source_records", str(exc))
                else:
                    library = row["ingest_lib"]
                    if not isinstance(library, str) or not library.strip():
                        issue("ingest_lib", "invalid_ingest_lib", "Official source library must be nonempty text.")

                if bad:
                    skipped[table_name] += 1
                    progress.update(1)
                    continue
                retained[table_name] += 1
                group_key = (key, packed, mass)
                group = groups.get(group_key)
                if group is None:
                    group = groups[group_key] = {
                        "canonicalize_smiles": smiles, "canonicalize_inchikey14": key,
                        "canonicalize_exact_mass": mass, "fingerprint": packed,
                        "coconut_sources": [], "official_sources": {},
                    }
                elif smiles < group["canonicalize_smiles"]:
                    group["canonicalize_smiles"] = smiles
                if is_coconut:
                    group["coconut_sources"].extend(sources)
                    coconut_source_count += len(sources)
                else:
                    library_sources = group["official_sources"].get(library)
                    if library_sources is None:
                        library_sources = group["official_sources"][library] = {
                            "ingest_lib": library, "row_positions": [], "row_indices": [],
                        }
                    library_sources["row_positions"].append(position)
                    library_sources["row_indices"].append(index_text)
                progress.update(1)

    output_columns = label_columns + ["coconut_sources", "official_sources"]
    for group in groups.values():
        group["official_sources"] = list(group["official_sources"].values())
    df_candidates = pd.DataFrame(groups.values(), columns=output_columns)
    df_candidates["canonicalize_exact_mass"] = df_candidates["canonicalize_exact_mass"].astype(np.float64)
    summary = {
        "input_coconut_rows": len(df_coconut), "input_official_rows": len(df_extra_cleaned),
        "retained_coconut_rows": retained["df_coconut"], "retained_official_rows": retained["df_extra_cleaned"],
        "skipped_coconut_rows": skipped["df_coconut"], "skipped_official_rows": skipped["df_extra_cleaned"],
        "output_candidates": len(df_candidates), "output_structure_keys": df_candidates["canonicalize_inchikey14"].nunique(),
        "merged_input_rows": sum(retained.values()) - len(df_candidates),
        "coconut_source_records": coconut_source_count, "official_source_spectra": retained["df_extra_cleaned"],
        "shared_candidates": sum(bool(group["coconut_sources"]) and bool(group["official_sources"]) for group in groups.values()),
        "unverified_fingerprint_config_inputs": unverified,
        "deduplication_key": ["canonicalize_inchikey14", "fingerprint", "canonicalize_exact_mass"],
    }
    df_candidates.attrs["candidate_merge_summary"] = summary
    if any(len(frame) for _, frame in tables) and not unverified:
        df_candidates.attrs["fingerprint_config"] = expected_config.copy()
    if verbose:
        print(f"Candidates: input={len(df_coconut) + len(df_extra_cleaned):,}, retained={sum(retained.values()):,}, skipped={sum(skipped.values()):,}, merged={summary['merged_input_rows']:,}, output={len(df_candidates):,} rows.")
        print(f"Sources: COCONUT={coconut_source_count:,} original records; official={retained['df_extra_cleaned']:,} spectra; shared={summary['shared_candidates']:,} candidates.")
        if unverified:
            print(f"Fingerprint configuration metadata missing: {', '.join(unverified)}; supplied bytes were not chemically revalidated.")
    return df_candidates, pd.DataFrame(issues, columns=issue_columns)
