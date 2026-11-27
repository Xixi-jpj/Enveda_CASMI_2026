"""Clean unique input SMILES and expand S1-S12 results back to spectrum rows."""

from collections import Counter
from numbers import Integral
import re

import numpy as np
import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
from tqdm.auto import tqdm

from .official_ik14 import official_ik14


__all__ = ["clean_smiles"]

_ALLOWED_ELEMENTS = frozenset({"C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I"})
_OUTPUT_COLUMNS = (
    "cleaned_inchikey14", "cleaned_smiles", "cleaned_molecular_formula",
    "cleaned_exact_mass", "cleaning_flags",
)
_ISSUE_COLUMNS = (
    "smiles", "row_positions", "row_indices", "n_spectra", "action",
    "actions", "steps", "issue_types", "events",
)
_EXPECTED_ERRORS = (ValueError, RuntimeError, TypeError, OverflowError)


def _valid_key(value):
    """Reject missing/failed InChI conversions instead of equating two Nones."""
    return isinstance(value, str) and re.fullmatch(r"[A-Z]{14}", value) is not None


def _input_group(value):
    """Group literal strings exactly; collect missing scalars into one group."""
    if isinstance(value, str):
        return ("smiles", value), value
    if pd.api.types.is_scalar(value) and bool(pd.isna(value)):
        return ("missing",), None
    description = repr(value)
    return ("invalid", type(value).__module__, type(value).__qualname__, description), description


def _event(record, step, action, issue_type, message, **details):
    """Keep every relevant step in the single audit row for its input SMILES."""
    record["events"].append({"step": step, "action": action, "issue_type": issue_type,
                             "message": str(message), "details": details})
    if action == "drop":
        record["keep"] = False
    elif action == "mark" and issue_type not in record["flags"]:
        record["flags"].append(issue_type)


def _official_key(smiles, cache):
    """Reuse official results only for identical serialized molecule inputs."""
    if smiles not in cache:
        cache[smiles] = official_ik14(smiles)
    return cache[smiles]


def _update_step_statistics(statistics, record):
    """Count one original input at each reached step, using its ordered events."""
    dropped_at = next((event["step"] for event in record["events"] if event["action"] == "drop"), None)
    marked_at = {event["step"] for event in record["events"] if event["action"] == "mark"}
    modified_at = {event["step"] for event in record["events"] if event["action"] == "modify"}
    has_mark = False
    for counts in statistics:
        step = counts["step"]
        counts["input_unique_smiles"] += 1
        counts["marked_unique_smiles"] += int(step in marked_at)
        counts["modified_unique_smiles"] += int(step in modified_at)
        has_mark = has_mark or step in marked_at
        if step == dropped_at:
            counts["dropped_unique_smiles"] += 1
            break  # Deleted inputs never enter later steps.
        counts["retained_unique_smiles"] += 1
        counts["retained_marked_unique_smiles"] += int(has_mark)


def _clean_one_smiles(smiles, *, chooser, normalizer, uncharger, enumerator,
                      element_policy, isotope_policy, radical_policy, charge_policy, official_cache):
    """Perform S1-S12 once; never retain an RDKit Mol in the result cache."""
    record = {"keep": True, "flags": [], "events": [], "outputs": None}
    step = "S1"
    try:
        if not isinstance(smiles, str) or not smiles.strip():
            _event(record, step, "drop", "invalid_smiles", "SMILES must be a nonempty string.")
            return record
        parameters = Chem.SmilesParserParams()
        parameters.sanitize = False
        parameters.removeHs = False  # Keep explicit isotope H until S5.
        molecule = Chem.MolFromSmiles(smiles, parameters)
        if molecule is None or not molecule.GetNumAtoms():
            _event(record, step, "drop", "invalid_smiles", "RDKit could not parse a nonempty molecule.")
            return record

        step = "S2"
        Chem.SanitizeMol(molecule)

        step = "S3"
        molecule = chooser.choose(molecule)
        if molecule is None or not molecule.GetNumAtoms() or len(Chem.GetMolFrags(molecule)) != 1:
            raise ValueError("LargestFragmentChooser did not return one nonempty main fragment.")

        step = "S4"
        if element_policy != "skip":
            elements = {atom.GetSymbol() for atom in molecule.GetAtoms()}
            unusual = sorted(elements - _ALLOWED_ELEMENTS)
            lacks_carbon = "C" not in elements
            if unusual or lacks_carbon:
                _event(record, step, element_policy, "rare_element",
                       "Main fragment contains disallowed elements or has no carbon atom.",
                       disallowed_elements=unusual, has_carbon=not lacks_carbon,
                       reasons=(["disallowed_elements"] if unusual else []) + (["no_carbon"] if lacks_carbon else []))
                if element_policy == "drop":
                    return record

        step = "S5"
        isotopes = [{"atom_index": atom.GetIdx(), "element": atom.GetSymbol(), "isotope": atom.GetIsotope()}
                    for atom in molecule.GetAtoms() if atom.GetIsotope()]
        if isotopes:
            if isotope_policy == "drop":
                _event(record, step, "drop", "isotope_structure", "Main fragment contains isotope labels.", atoms=isotopes)
                return record
            for atom in molecule.GetAtoms():
                atom.SetIsotope(0)
            _event(record, step, "modify", "isotope_labels_removed",
                   "Removed isotope labels; retained the molecule without adding an output flag.", atoms=isotopes)
        # After isotope handling, unify safely removable ordinary explicit H
        # for every surviving molecule, including unlabeled input structures.
        molecule = Chem.RemoveHs(molecule)

        step = "S6"
        radicals = [{"atom_index": atom.GetIdx(), "electrons": atom.GetNumRadicalElectrons()}
                    for atom in molecule.GetAtoms() if atom.GetNumRadicalElectrons()]
        if radicals:
            _event(record, step, radical_policy, "radical", "Main fragment contains radical electrons.", atoms=radicals)
            if radical_policy == "drop":
                return record

        step = "S7"
        molecule = normalizer.normalize(molecule)
        if molecule is None or not molecule.GetNumAtoms():
            raise ValueError("Normalizer returned no usable molecule.")

        step = "S8"
        # Always call the default Uncharger, even when total charge is already
        # zero. force=True would incorrectly make betaine/trigonelline +1.
        molecule = uncharger.uncharge(molecule)
        if molecule is None or not molecule.GetNumAtoms():
            raise ValueError("Uncharger returned no usable molecule.")
        charge = int(Chem.GetFormalCharge(molecule))
        if charge:
            _event(record, step, charge_policy, "nonzero_net_charge",
                   "The molecule still has nonzero net formal charge after uncharging.", net_charge=charge)
            if charge_policy == "drop":
                return record
        molecule_s8 = Chem.Mol(molecule)

        step = "S9"
        # Canonicalize returns only Mol. Audit status with a separate enumeration:
        # neither its logging nor its callback reliably exposes final status.
        audit = enumerator.Enumerate(Chem.Mol(molecule))
        enumeration_status = str(audit.status)
        num_tautomers = len(audit)
        incomplete = audit.status != rdMolStandardize.TautomerEnumeratorStatus.Completed
        del audit
        molecule = enumerator.Canonicalize(Chem.Mol(molecule))
        if molecule is None or not molecule.GetNumAtoms():
            raise ValueError("Canonicalize returned no usable molecule.")
        if incomplete:
            _event(record, step, "mark", "tautomer_incomplete",
                   "Tautomer enumeration did not complete; retained Canonicalize output for subsequent checks.",
                   tautomer_status=enumeration_status, num_tautomers=num_tautomers,
                   max_tautomers=enumerator.GetMaxTautomers(), max_transforms=enumerator.GetMaxTransforms())

        step = "S10"
        Chem.RemoveStereochemistry(molecule)
        molecule_s10 = Chem.Mol(molecule)

        step = "S11"
        cleaned_smiles = Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)
        full_key = Chem.MolToInchiKey(molecule)
        key14 = full_key.split("-")[0] if full_key else None
        formula = rdMolDescriptors.CalcMolFormula(molecule)
        mass = float(rdMolDescriptors.CalcExactMolWt(molecule))
        if not cleaned_smiles or not _valid_key(key14) or not formula or not np.isfinite(mass) or mass <= 0:
            raise ValueError("Could not generate valid cleaned SMILES, InChIKey14, formula and positive exact mass.")

        step = "S12"
        smiles_s8 = Chem.MolToSmiles(molecule_s8, canonical=True, isomericSmiles=True)
        smiles_s10 = Chem.MolToSmiles(molecule_s10, canonical=True, isomericSmiles=True)
        official_s8 = _official_key(smiles_s8, official_cache)
        official_s10 = _official_key(smiles_s10, official_cache)
        if not _valid_key(official_s8) or not _valid_key(official_s10):
            _event(record, step, "drop", "official_inchikey_failed",
                   "official_ik14 did not return a valid key for both structure checkpoints.",
                   official_s8=official_s8, official_s10=official_s10, cleaned_inchikey14=key14,
                   smiles_s8=smiles_s8, smiles_s10=smiles_s10)
            return record
        if official_s8 != key14 or official_s10 != key14:
            _event(record, step, "drop", "inchikey_mismatch",
                   "Official S8/S10 keys and the S11 cleaned key are not all identical.",
                   official_s8=official_s8, official_s10=official_s10, cleaned_inchikey14=key14,
                   smiles_s8=smiles_s8, smiles_s10=smiles_s10)
            return record
        record["outputs"] = {
            "cleaned_inchikey14": key14, "cleaned_smiles": cleaned_smiles,
            "cleaned_molecular_formula": formula, "cleaned_exact_mass": mass,
        }
    except _EXPECTED_ERRORS as exc:
        codes = {"S1": "invalid_smiles", "S2": "sanitize_failed", "S3": "fragment_selection_failed",
                 "S4": "element_check_failed", "S5": "isotope_processing_failed", "S6": "radical_check_failed",
                 "S7": "normalization_failed", "S8": "neutralization_failed", "S9": "tautomer_failed",
                 "S10": "stereo_removal_failed", "S11": "descriptor_failed", "S12": "official_inchikey_failed"}
        _event(record, step, "drop", codes[step], f"{type(exc).__name__}: {exc}")
    return record


def clean_smiles(
    df: pd.DataFrame,
    smiles_column: str,
    *,
    element_policy: str = "drop",
    isotope_policy: str = "drop",
    radical_policy: str = "drop",
    charge_policy: str = "drop",
    max_tautomers: int | None = None,
    max_transforms: int | None = None,
    show_progress: bool = True,
    verbose: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clean structures in S1-S12 order while keeping one row per spectrum.

    Parameters
    ----------
    df : pandas.DataFrame
        Spectrum rows. Existing columns, surviving row order/index and peak
        arrays are preserved. Nothing is written to disk or modified in place.
    smiles_column : str
        Name of the original SMILES column; identical literal strings share
        one processing result. Equivalent but differently written SMILES are
        processed separately. Missing scalar inputs form one failed group.
    element_policy : {'drop', 'mark', 'skip'}, default 'drop'
        S4 checks the S3 main fragment for C,H,N,O,P,S,F,Cl,Br,I only and at
        least one carbon. Mark retains it with 'rare_element'; skip disables
        both checks. Later processing/consistency failures can still remove it.
    isotope_policy : {'drop', 'remove'}, default 'drop'
        S5 drops labeled structures or removes isotope labels. Removal is
        recorded as action='modify' in df_issues, without an output flag.
        Afterwards RemoveHs unifies ordinary explicit/implicit H notation for
        every survivor. That routine representation change is not an issue.
    radical_policy : {'drop', 'mark'}, default 'drop'
        S6 drops radical structures or retains them with the 'radical' flag.
    charge_policy : {'drop', 'mark'}, default 'drop'
        S8 first attempts uncharging. A remaining nonzero NET charge causes
        deletion or the 'nonzero_net_charge' output flag. Marked structures
        continue through S9-S12 and can still fail those checks. Net-zero
        structures are neither deleted nor marked for their local charges.
    max_tautomers, max_transforms : int or None, default None
        Optional positive S9 enumeration limits. None uses installed RDKit
        defaults (both 1000 in tested RDKit 2026.03.3). These limits do NOT
        change official_ik14's enumerator. S9 incomplete output is marked and
        retained for S10-S12; a later S12 mismatch still causes deletion.
    show_progress, verbose : bool, default True
        Display progress over unique inputs and print spectrum/group counts
        plus S1-S12 statistics after completion. Each step reports entered,
        retained, dropped, newly marked and retained-with-any-mark inputs,
        plus retained / initial unique inputs as a percentage. Counts refer
        to distinct ORIGINAL SMILES, not deduplicated cleaned structures.

    Returns
    -------
    df_result : pandas.DataFrame
        Retained spectrum rows with exactly five added columns:
        cleaned_inchikey14, cleaned_smiles, cleaned_molecular_formula,
        cleaned_exact_mass (Da), and cleaning_flags (a list of strings).
        Unmarked rows contain []. Output-name collisions raise ValueError.
        attrs['smiles_cleaning_summary'] contains settings and audit counts.
        Its 'step_statistics' is a list of S1-S12 dictionaries. Each step's
        marked_unique_smiles counts inputs marked AT that step (once per
        input); retained_marked_unique_smiles counts survivors with any flag
        from steps up to that point. modified_unique_smiles counts S5 isotope
        removal, not flags. retained_fraction_of_initial is a fraction in
        [0, 1], defined as 0 for empty input. Earlier step counts still include
        inputs that fail later steps; there are no extra RDKit calculations.
    df_issues : pandas.DataFrame
        One row per unique original SMILES with a deletion, mark or isotope
        removal event. row_positions are zero-based input iloc positions;
        row_indices preserve possibly repeated index labels. events contains
        step/action/issue_type/message/details dictionaries for all issues in
        processing order. action is the final outcome (drop > mark > modify);
        actions lists all event actions, so earlier modifications/marks remain
        visible even when a later step deletes the molecule. Only S5 isotope
        removal is logged as a normal modification; routine S3/S7/S8/S9/S10
        transformations do not generate issues by themselves.

    Notes
    -----
    S1 parses without sanitization or H removal; S2 explicitly sanitizes. S3
    uses LargestFragmentChooser(preferOrganic=True). Element/isotope/radical
    checks apply to that selected fragment, not discarded counterions.
    S5 checks isotope labels before safely removing ordinary explicit H.
    S7 uses Normalizer. S8 calls default Uncharger for every molecule, including
    net-zero zwitterions. Nonzero NET charge after S8 is handled according to
    charge_policy; local charges such as nitro, N-oxide and permanent
    zwitterion sites with net-zero charge are always allowed.
    S9 uses Canonicalize output; a separate Enumerate call audits final status
    because Canonicalize logs/callbacks do not reliably expose completion.
    Both use reassignStereo=False, as Canonicalize does internally. S10 removes
    stereochemistry. S11 computes structure labels/formula/exact mass. S12
    converts private S8/S10 checkpoints to SMILES for the existing official_ik14
    function; both valid official keys must equal the S11 key. Its source and
    enumerator settings are never changed. Exact repeated official inputs are
    cached within the call. This function applies no mass-range or precursor
    error filter and does not compute fingerprints or clean peak arrays.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")
    if not isinstance(smiles_column, str) or smiles_column not in df.columns:
        raise ValueError("smiles_column must name an existing DataFrame column.")
    if not df.columns.is_unique:
        raise ValueError("Input column names must be unique.")
    collisions = sorted(set(_OUTPUT_COLUMNS).intersection(df.columns))
    if collisions:
        raise ValueError(f"Output columns already exist; refusing to overwrite: {collisions}.")
    for name, value, allowed in (
        ("element_policy", element_policy, {"drop", "mark", "skip"}),
        ("isotope_policy", isotope_policy, {"drop", "remove"}),
        ("radical_policy", radical_policy, {"drop", "mark"}),
        ("charge_policy", charge_policy, {"drop", "mark"}),
    ):
        if not isinstance(value, str) or value not in allowed:
            raise ValueError(f"{name} must be one of {sorted(allowed)}.")
    for name, value in (("max_tautomers", max_tautomers), ("max_transforms", max_transforms)):
        if value is not None and (isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral)
                                  or not 1 <= value <= 2**32 - 1):
            raise ValueError(f"{name} must be a positive unsigned 32-bit integer or None.")
    for name, value in (("show_progress", show_progress), ("verbose", verbose)):
        if not isinstance(value, bool):
            raise TypeError(f"{name} must be a boolean.")

    chooser = rdMolStandardize.LargestFragmentChooser(preferOrganic=True)
    normalizer = rdMolStandardize.Normalizer()
    uncharger = rdMolStandardize.Uncharger()
    enumerator = rdMolStandardize.TautomerEnumerator()
    enumerator.SetReassignStereo(False)
    if max_tautomers is not None:
        enumerator.SetMaxTautomers(int(max_tautomers))
    if max_transforms is not None:
        enumerator.SetMaxTransforms(int(max_transforms))

    groups = {}
    for position, value in enumerate(df[smiles_column]):
        identity, display_value = _input_group(value)
        if identity not in groups:
            groups[identity] = {"value": value, "smiles": display_value, "positions": []}
        groups[identity]["positions"].append(position)
    row_records = [None] * len(df)
    official_cache, issues = {}, []
    dropped_unique = marked_unique = modified_unique = 0
    issue_unique_counts, issue_spectrum_counts = Counter(), Counter()
    step_statistics = [
        {"step": f"S{i}", "input_unique_smiles": 0, "retained_unique_smiles": 0,
         "dropped_unique_smiles": 0, "marked_unique_smiles": 0,
         "retained_marked_unique_smiles": 0, "modified_unique_smiles": 0}
        for i in range(1, 13)
    ]
    with rdBase.BlockLogs(), tqdm(total=len(groups), desc="Clean unique SMILES", unit="SMILES", disable=not show_progress) as progress:
        for group in groups.values():
            record = _clean_one_smiles(
                group["value"], chooser=chooser, normalizer=normalizer, uncharger=uncharger,
                enumerator=enumerator, element_policy=element_policy, isotope_policy=isotope_policy,
                radical_policy=radical_policy, charge_policy=charge_policy, official_cache=official_cache,
            )
            _update_step_statistics(step_statistics, record)
            positions = group["positions"]
            if record["keep"]:
                for position in positions:
                    row_records[position] = record
            else:
                dropped_unique += 1
            if record["events"]:
                actions = list(dict.fromkeys(event["action"] for event in record["events"]))
                action = "drop" if not record["keep"] else ("mark" if record["flags"] else "modify")
                marked_unique += int(action == "mark")
                modified_unique += int(action == "modify")
                codes = list(dict.fromkeys(event["issue_type"] for event in record["events"]))
                issue_unique_counts.update(codes)
                issue_spectrum_counts.update({code: len(positions) for code in codes})
                issues.append({"smiles": group["smiles"], "row_positions": positions.copy(),
                               "row_indices": [df.index[p] for p in positions], "n_spectra": len(positions),
                               "action": action, "actions": actions,
                               "steps": list(dict.fromkeys(event["step"] for event in record["events"])),
                               "issue_types": codes, "events": record["events"]})
            progress.update(1)

    kept = [p for p, record in enumerate(row_records) if record is not None]
    df_result = df.iloc[kept].copy()
    for name in _OUTPUT_COLUMNS:
        if name == "cleaning_flags":
            values = [row_records[p]["flags"].copy() for p in kept]
        else:
            values = [row_records[p]["outputs"][name] for p in kept]
        if name == "cleaned_exact_mass":
            df_result[name] = np.asarray(values, dtype=np.float64)
        else:
            array = np.empty(len(values), dtype=object)
            for i, value in enumerate(values):
                array[i] = value
            df_result[name] = array
    df_issues = pd.DataFrame(issues, columns=_ISSUE_COLUMNS)
    df_issues["n_spectra"] = df_issues["n_spectra"].astype(np.int64)
    for counts in step_statistics:
        counts["retained_fraction_of_initial"] = counts["retained_unique_smiles"] / len(groups) if groups else 0.0
    summary = {
        "input_spectra": len(df), "output_spectra": len(df_result), "dropped_spectra": len(df) - len(df_result),
        "marked_output_spectra": sum(bool(row_records[p]["flags"]) for p in kept),
        "unique_input_groups": len(groups), "dropped_unique_groups": dropped_unique,
        "retained_unique_groups": len(groups) - dropped_unique,
        "retained_fraction_of_initial": step_statistics[-1]["retained_fraction_of_initial"],
        "step_statistics": step_statistics,
        "marked_retained_unique_groups": marked_unique, "modified_only_retained_unique_groups": modified_unique,
        "issue_unique_counts": dict(issue_unique_counts), "issue_spectrum_counts": dict(issue_spectrum_counts),
        "official_unique_inputs": len(official_cache), "rdkit_version": rdBase.rdkitVersion,
        "smiles_column": smiles_column, "element_policy": element_policy, "isotope_policy": isotope_policy,
        "radical_policy": radical_policy, "charge_policy": charge_policy,
        "max_tautomers": enumerator.GetMaxTautomers(),
        "max_transforms": enumerator.GetMaxTransforms(), "uncharger": "RDKit defaults (force=False)",
    }
    df_result.attrs["smiles_cleaning_summary"] = summary
    if verbose:
        print(f"SMILES cleaning: {len(df):,} spectra / {len(groups):,} unique inputs -> "
              f"{len(df_result):,} spectra; dropped {summary['dropped_spectra']:,}, "
              f"marked {summary['marked_output_spectra']:,}; {len(df_issues):,} unique issue rows.")
        print(f"Initial unique SMILES inputs: {len(groups):,}; final retained: "
              f"{summary['retained_unique_groups']:,} ({summary['retained_fraction_of_initial']:.2%}).")
        print("S1-S12 counts use distinct original inputs (missing values form one group).")
        report = pd.DataFrame(step_statistics).rename(columns={
            "input_unique_smiles": "entered", "retained_unique_smiles": "retained",
            "dropped_unique_smiles": "dropped", "marked_unique_smiles": "new_marks",
            "retained_marked_unique_smiles": "retained_marked", "modified_unique_smiles": "modified",
            "retained_fraction_of_initial": "retained/initial",
        })
        report["retained/initial"] = report["retained/initial"].map(lambda value: f"{value:.2%}")
        print(report.to_string(index=False))
        print("new_marks: marked at this step; retained_marked: survivors with any flag so far; "
              "modified: isotope removal without a flag.")
        for code, count in sorted(issue_spectrum_counts.items()):
            print(f"  {code}: {count:,} spectra / {issue_unique_counts[code]:,} unique inputs")
    return df_result, df_issues
