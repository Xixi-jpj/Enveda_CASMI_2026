"""Infer neutral monomer masses from measured precursor m/z and adducts."""

from functools import lru_cache
import math
from numbers import Real
import re

from rdkit import Chem


# CODATA 2018 electron mass in unified atomic mass units (equivalent to Da).
# https://physics.nist.gov/cuu/pdf/wall_2018.pdf
ELECTRON_MASS_DA = 0.000548579909065

_ADDUCT_PATTERN = re.compile(
    r"\[(?P<multimer>[1-9][0-9]*)?M(?P<terms>(?:[+-][A-Za-z0-9]+)*)\]"
    r"(?P<charge>[1-9][0-9]*)?(?P<sign>[+-])"
)
_TERM_PATTERN = re.compile(r"([+-])([A-Za-z0-9]+)")
_FORMULA_TERM_PATTERN = re.compile(r"([1-9][0-9]*)?([A-Za-z][A-Za-z0-9]*)")
_ATOM_PATTERN = re.compile(r"([A-Z][a-z]?)([1-9][0-9]*)?")


@lru_cache(maxsize=1)
def _atomic_masses() -> dict[str, float]:
    """Cache RDKit's most-common-isotope masses without guessing symbols."""
    table = Chem.GetPeriodicTable()
    return {
        table.GetElementSymbol(number): float(table.GetMostCommonIsotopeMass(number))
        for number in range(1, 119)
    }


@lru_cache(maxsize=256)
def _formula_mass(formula: str) -> float:
    """Parse a plain elemental formula, rejecting unsupported notation."""
    masses = _atomic_masses()
    position, total = 0, 0.0
    for match in _ATOM_PATTERN.finditer(formula):
        if match.start() != position:
            raise ValueError(f"Unsupported elemental formula in adduct: {formula!r}.")
        symbol, count_text = match.groups()
        if symbol not in masses:
            # Validate before calling RDKit so unknown symbols do not log errors.
            raise ValueError(f"Unknown element {symbol!r} in adduct formula {formula!r}.")
        count = int(count_text) if count_text else 1
        try:
            total += masses[symbol] * count
        except OverflowError as exc:
            raise ValueError("Adduct formula mass exceeds the supported numeric range.") from exc
        position = match.end()
    if position != len(formula) or position == 0 or not math.isfinite(total) or total <= 0:
        raise ValueError(f"Unsupported elemental formula in adduct: {formula!r}.")
    return total


@lru_cache(maxsize=512)
def _parse_adduct(adduct: str) -> tuple[int, int, float]:
    """Return monomer multiplicity, signed charge and neutral-atom mass shift."""
    match = _ADDUCT_PATTERN.fullmatch(adduct)
    if match is None:
        raise ValueError(f"Unsupported adduct notation: {adduct!r}.")
    multimer = int(match.group("multimer") or "1")
    charge = int(match.group("charge") or "1")
    if match.group("sign") == "-":
        charge = -charge

    shift = 0.0
    for sign, term in _TERM_PATTERN.findall(match.group("terms")):
        parsed = _FORMULA_TERM_PATTERN.fullmatch(term)
        if parsed is None:
            raise ValueError(f"Unsupported adduct term: {term!r}.")
        count_text, formula = parsed.groups()
        count = int(count_text) if count_text else 1
        try:
            shift += (1 if sign == "+" else -1) * count * _formula_mass(formula)
        except OverflowError as exc:
            raise ValueError("Adduct mass shift exceeds the supported numeric range.") from exc
    if not math.isfinite(shift):
        raise ValueError("Adduct mass shift must be finite.")
    return multimer, charge, shift


def neutral_mass_from_adduct(precursor_mz: float, adduct: str) -> float:
    """Infer a neutral monomer mass from precursor m/z and an explicit adduct.

    Parameters
    ----------
    precursor_mz : real number
        Finite, strictly positive measured precursor mass-to-charge ratio.
    adduct : str
        Explicit notation '[nM+formula-formula]z+' or its negative-charge
        equivalent. Monomer multiplicity n and charge magnitude z default
        to 1. Formula terms may have positive integer coefficients, such as
        '-2H2O'. Examples include '[M+H]+', '[M-H]-', '[M+Na]+',
        '[2M+H]+', '[M+2H]2+' and '[M-2H2O+H]+'. Bare '[M]+' and
        '[M]-' are supported. A leading number in a term is always a formula
        multiplier, not an isotope mass number. Unknown adducts, aliases,
        bracketed isotope labels, parentheses, fractional counts and
        whitespace are rejected.

    Returns
    -------
    mass : float
        Finite positive neutral mass in Da, divided by the monomer
        multiplicity for multimer adducts.

    Raises
    ------
    ValueError
        If m/z or adduct notation is invalid, an elemental symbol is unknown,
        or the inferred neutral mass is nonpositive or nonfinite.

    Notes
    -----
    Let q be the signed ion charge, n the monomer multiplicity, and delta
    the signed sum of added/lost elemental-formula masses. The calculation
    is (precursor_mz * abs(q) - delta + q * ELECTRON_MASS_DA) / n.
    RDKit's GetMostCommonIsotopeMass supplies neutral-atom masses. Positive
    ions have lost electrons, so q electron masses must be added back;
    negative ions gain electrons and require the opposite correction.
    Thus the '[M+H]+' mass shift is atomic hydrogen minus one electron.

    Only measured m/z and the adduct string are used. No true structure,
    molecular formula from a label, or SMILES is consulted. Parsed adducts
    and formula masses use bounded in-memory caches; this function writes
    no files and does not replace the original precursor values.
    """
    if isinstance(precursor_mz, bool) or not isinstance(precursor_mz, Real):
        raise ValueError("precursor_mz must be a finite positive real number.")
    try:
        mz = float(precursor_mz)
    except (OverflowError, ValueError) as exc:
        raise ValueError("precursor_mz must be a finite positive real number.") from exc
    if not math.isfinite(mz) or mz <= 0:
        raise ValueError("precursor_mz must be a finite positive real number.")
    if not isinstance(adduct, str) or not adduct:
        raise ValueError("adduct must be a nonempty explicit adduct string.")

    multimer, charge, shift = _parse_adduct(adduct)
    try:
        mass = (mz * abs(charge) - shift + charge * ELECTRON_MASS_DA) / multimer
    except OverflowError as exc:
        raise ValueError("Inferred neutral mass exceeds the supported numeric range.") from exc
    if not math.isfinite(mass) or mass <= 0:
        raise ValueError("Inferred neutral mass must be finite and positive.")
    return mass
