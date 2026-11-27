"""Build four structure fingerprints and reuse a frozen training vocabulary."""

from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import json
from numbers import Integral
from pathlib import Path
import re

import numpy as np
import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem import rdFingerprintGenerator
from tqdm.auto import tqdm


__all__ = ["split_fingerprint_data", "build_fingerprints",
           "save_fingerprint_vocabulary", "load_fingerprint_vocabulary"]

_BINARY = "fingerprint_morgan2048"
_MORGAN02 = "fingerprint_morgan_r0_2"
_MORGAN3 = "fingerprint_morgan_r3"
_ATOM_PAIR = "fingerprint_atom_pair"
_COLUMNS = (_BINARY, _MORGAN02, _MORGAN3, _ATOM_PAIR)
_THRESHOLDS = {_MORGAN02: (1, 2, 4), _MORGAN3: (1, 2), _ATOM_PAIR: (1, 2, 4, 8)}
_ISSUE_COLUMNS = ("smiles", "row_positions", "row_indices", "n_spectra", "action", "issue_types", "events")
_UINT32_MAX = int(np.iinfo(np.uint32).max)
_CONFIG = {
    "morgan": {"radius": 3, "includeChirality": False, "useBondTypes": True,
               "includeRingMembership": True, "onlyNonzeroInvariants": False,
               "includeRedundantEnvironments": False, "countSimulation": False,
               "numBitsPerFeature": 1},
    "morgan2048": {"radius": 2, "fpSize": 2048, "countSimulation": False, "bitorder": "big"},
    "atom_pair": {"minDistance": 1, "maxDistance": 30, "includeChirality": False,
                  "use2D": True, "countSimulation": False},
    "thresholds": {name: list(values) for name, values in _THRESHOLDS.items()},
    "storage": {_BINARY: "packed_bytes_big", _MORGAN02: "sorted_uint32_on_indices",
                _MORGAN3: "sorted_uint32_on_indices", _ATOM_PAIR: "sorted_uint32_on_indices"},
    "structure_frequency": "unique_key_any_variant_reaches_threshold",
    "morgan_feature_identity": "radius_and_sparse_id",
}


class _FingerprintError(Exception):
    """Carry per-head failures while treating the four outputs atomically."""

    def __init__(self, events):
        self.events = events
        super().__init__("; ".join(event["message"] for event in events))


def _event(head, issue_type, message):
    return {"head": head, "issue_type": issue_type, "message": str(message)}


def _valid_key(value):
    return isinstance(value, str) and re.fullmatch(r"[A-Z]{14}", value) is not None


def _smiles_group(value):
    """Use exact SMILES strings for caching, independently of structure keys."""
    if isinstance(value, str):
        return ("smiles", value), value
    if pd.api.types.is_scalar(value) and bool(pd.isna(value)):
        return ("missing",), None
    description = repr(value)
    return ("invalid", type(value).__qualname__, description), description


def _generators():
    morgan = rdFingerprintGenerator.GetMorganGenerator(
        radius=3, fpSize=2048, countSimulation=False, includeChirality=False,
        useBondTypes=True, includeRingMembership=True, onlyNonzeroInvariants=False,
        includeRedundantEnvironments=False,
    )
    morgan.GetOptions().numBitsPerFeature = 1
    atom_pair = rdFingerprintGenerator.GetAtomPairGenerator(
        minDistance=1, maxDistance=30, includeChirality=False,
        use2D=True, countSimulation=False,
    )
    return morgan, atom_pair


def _calculate_structure_features(smiles, morgan_generator, atom_pair_generator):
    """Parse once, call Morgan once and AtomPair once, and keep compact counts."""
    if not isinstance(smiles, str) or not smiles.strip():
        raise _FingerprintError([_event("input", "invalid_smiles", "SMILES must be a nonempty string.")])
    with rdBase.BlockLogs():
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None or mol.GetNumAtoms() == 0:
                raise ValueError("RDKit could not parse a nonempty sanitized molecule.")
        except MemoryError:
            raise
        except Exception as exc:
            raise _FingerprintError([_event("input", "invalid_smiles", exc)]) from exc

        result, events = {}, []
        try:
            additional = rdFingerprintGenerator.AdditionalOutput()
            additional.AllocateBitInfoMap()
            sparse = morgan_generator.GetSparseCountFingerprint(mol, additionalOutput=additional)
            counts = sparse.GetNonzeroElements()
            info = additional.GetBitInfoMap()
            if set(counts) != set(info) or any(counts[code] != len(info[code]) for code in counts):
                raise ValueError("Morgan counts do not match bitInfo occurrences.")
            environments = Counter()
            for code, occurrences in info.items():
                for _, radius in occurrences:
                    if not 0 <= radius <= 3:
                        raise ValueError("Unexpected Morgan radius outside 0-3.")
                    environments[(int(radius), int(code))] += 1
            rows = [(radius, code, count) for (radius, code), count in sorted(environments.items())]
            if any(code > _UINT32_MAX or count > _UINT32_MAX for _, code, count in rows):
                raise ValueError("Morgan identifier/count exceeds uint32 storage.")
            result["morgan_counts"] = np.asarray(rows, dtype=np.uint32).reshape(-1, 3)
            # The r<=2 environments are identical to a separate standard radius=2 call.
            binary = np.zeros(2048, dtype=np.uint8)
            for radius, code, _ in rows:
                if radius <= 2:
                    binary[code % 2048] = 1
            result[_BINARY] = np.packbits(binary, bitorder="big").tobytes()
        except MemoryError:
            raise
        except Exception as exc:
            events.extend(_event(head, "morgan_generation_failed", exc)
                          for head in (_BINARY, _MORGAN02, _MORGAN3))
        try:
            counts = atom_pair_generator.GetSparseCountFingerprint(mol).GetNonzeroElements()
            if any(code < 0 or code > _UINT32_MAX or count <= 0 or count > _UINT32_MAX
                   for code, count in counts.items()):
                raise ValueError("AtomPair identifier/count exceeds uint32 storage.")
            result["atom_pair_counts"] = np.asarray(sorted(counts.items()), dtype=np.uint32).reshape(-1, 2)
        except MemoryError:
            raise
        except Exception as exc:
            events.append(_event(_ATOM_PAIR, "atom_pair_generation_failed", exc))
    if events:
        raise _FingerprintError(events)
    return result


def _validate_raw_features(raw):
    """Reject malformed results instead of substituting all-zero labels."""
    events = []
    if not isinstance(raw, dict):
        raise _FingerprintError([_event("all", "invalid_fingerprint_result", "Expected a feature dictionary.")])
    if not isinstance(raw.get(_BINARY), bytes) or len(raw[_BINARY]) != 256:
        events.append(_event(_BINARY, "invalid_fingerprint_result", "Binary Morgan must contain 256 bytes."))
    for name, width, heads in (("morgan_counts", 3, (_MORGAN02, _MORGAN3)),
                               ("atom_pair_counts", 2, (_ATOM_PAIR,))):
        array = raw.get(name)
        valid = (isinstance(array, np.ndarray) and array.ndim == 2 and array.shape[1] == width
                 and array.dtype == np.dtype(np.uint32))
        if valid:
            valid = bool(np.all(array[:, -1] > 0))
            identities = [tuple(int(value) for value in row[:-1]) for row in array]
            valid = valid and len(set(identities)) == len(identities)
            if name == "morgan_counts":
                valid = valid and bool(np.all(array[:, 0] <= 3))
        if not valid:
            events.extend(_event(head, "invalid_fingerprint_result", f"Malformed {name} array.") for head in heads)
    if events:
        raise _FingerprintError(events)


def _head_counts(raw):
    """Separate Morgan layers; do not pool counts across radius or SMILES."""
    counts = {_MORGAN02: {}, _MORGAN3: {}, _ATOM_PAIR: {}}
    for radius, code, count in raw["morgan_counts"]:
        head = _MORGAN3 if radius == 3 else _MORGAN02
        counts[head][(int(radius), int(code))] = int(count)
    for code, count in raw["atom_pair_counts"]:
        counts[_ATOM_PAIR][(int(code),)] = int(count)
    return counts


def _json_payload(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def _vocabulary_id(vocabulary):
    payload = {name: value for name, value in vocabulary.items() if name != "vocabulary_id"}
    return hashlib.sha256(_json_payload(payload).encode("utf-8")).hexdigest()


def _fit_vocabulary(records, excluded, minimum, show_progress):
    """Count support once per key and threshold, using max across its variants."""
    by_key = defaultdict(list)
    for record in records:
        if not record["events"]:
            by_key[record["key"]].append(record)
    support = {head: Counter() for head in _THRESHOLDS}
    eligible = [key for key in by_key if key not in excluded]
    for key in tqdm(eligible, desc="Fit fingerprint vocabulary", unit="structure", disable=not show_progress):
        maximum = {head: {} for head in _THRESHOLDS}
        for record in by_key[key]:
            for head, counts in _head_counts(record["raw"]).items():
                target = maximum[head]
                for identity, count in counts.items():
                    target[identity] = max(target.get(identity, 0), count)
        for head, counts in maximum.items():
            for identity, count in counts.items():
                for threshold in _THRESHOLDS[head]:
                    if count >= threshold:
                        support[head][(*identity, threshold)] += 1
    heads = {_BINARY: {"n_bits": 2048, "features": []}}
    for head, frequencies in support.items():
        features = [list(identity) + [int(frequency)] for identity, frequency in sorted(frequencies.items())
                    if frequency >= minimum]
        if len(features) > _UINT32_MAX:
            raise ValueError("Vocabulary exceeds uint32 index storage.")
        heads[head] = {"n_bits": len(features), "features": features}
    vocabulary = {
        "schema_version": 1, "rdkit_version": rdBase.rdkitVersion,
        "config": deepcopy(_CONFIG), "min_structure_frequency": minimum,
        "fit_summary": {
            "n_structures": len(eligible),
            "n_unique_smiles": sum(len(by_key[key]) for key in eligible),
            "excluded_structure_keys": len(set(by_key).intersection(excluded)),
            "excluded_unique_smiles": sum(len(by_key[key]) for key in by_key if key in excluded),
            "requested_exclusion_keys": len(excluded),
            "exclusion_keys_sha256": hashlib.sha256(_json_payload(sorted(excluded)).encode("utf-8")).hexdigest(),
        },
        "heads": heads,
    }
    vocabulary["vocabulary_id"] = _vocabulary_id(vocabulary)
    return vocabulary


def _validate_vocabulary(vocabulary):
    """Validate frozen dimensions, version, feature semantics and checksum."""
    if not isinstance(vocabulary, dict):
        raise TypeError("vocabulary must be a dictionary returned by build_fingerprints or load_fingerprint_vocabulary.")
    try:
        result = json.loads(_json_payload(vocabulary))
        if type(result["schema_version"]) is not int or result["schema_version"] != 1:
            raise ValueError("Unsupported fingerprint vocabulary schema.")
        if result["rdkit_version"] != rdBase.rdkitVersion:
            raise ValueError("Vocabulary RDKit version differs from the current runtime; use the pinned version.")
        if result["config"] != _CONFIG:
            raise ValueError("Vocabulary fingerprint parameters or storage formats do not match this module.")
        minimum = result["min_structure_frequency"]
        n_structures = result["fit_summary"]["n_structures"]
        if type(minimum) is not int or minimum < 1 or type(n_structures) is not int or n_structures < 0:
            raise ValueError("Invalid vocabulary frequency metadata.")
        if set(result["heads"]) != set(_COLUMNS):
            raise ValueError("Vocabulary must describe exactly the four fingerprint heads.")
        for head in _COLUMNS:
            spec = result["heads"][head]
            dimension, features = spec["n_bits"], spec["features"]
            if type(dimension) is not int or not 0 <= dimension <= _UINT32_MAX or not isinstance(features, list):
                raise ValueError(f"Invalid vocabulary dimension/features for {head}.")
            if head == _BINARY:
                if dimension != 2048 or features != []:
                    raise ValueError("Standard Morgan must remain 2048 bits without a learned vocabulary.")
                continue
            if dimension != len(features):
                raise ValueError(f"Vocabulary dimension and feature count disagree for {head}.")
            width = 3 if head == _ATOM_PAIR else 4
            previous, supports = None, {}
            for feature in features:
                if not isinstance(feature, list) or len(feature) != width or any(type(v) is not int for v in feature):
                    raise ValueError(f"Malformed feature record in {head}.")
                identity, threshold, frequency = tuple(feature[:-2]), feature[-2], feature[-1]
                if not 0 <= identity[-1] <= _UINT32_MAX or threshold not in _THRESHOLDS[head]:
                    raise ValueError(f"Invalid ID or threshold in {head}.")
                if head != _ATOM_PAIR and identity[0] not in ((3,) if head == _MORGAN3 else (0, 1, 2)):
                    raise ValueError(f"Morgan feature is assigned to the wrong radius head: {head}.")
                key = (*identity, threshold)
                if previous is not None and key <= previous:
                    raise ValueError(f"Vocabulary features must be uniquely sorted in {head}.")
                if not minimum <= frequency <= n_structures:
                    raise ValueError(f"Invalid structure support for {head}.")
                for lower in _THRESHOLDS[head]:
                    if lower < threshold and supports.get((*identity, lower), -1) < frequency:
                        raise ValueError(f"Cumulative thresholds have inconsistent support in {head}.")
                previous, supports[key] = key, frequency
        if result["vocabulary_id"] != _vocabulary_id(result):
            raise ValueError("Vocabulary checksum does not match its contents.")
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError(f"Malformed fingerprint vocabulary: {exc}") from exc
    return result


def save_fingerprint_vocabulary(vocabulary, path, *, overwrite=False):
    """Explicitly save a validated vocabulary as JSON; never overwrite by default."""
    if not isinstance(overwrite, bool):
        raise TypeError("overwrite must be boolean.")
    validated = _validate_vocabulary(vocabulary)
    content = json.dumps(validated, ensure_ascii=False, indent=2, allow_nan=False)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w" if overwrite else "x", encoding="utf-8") as handle:
        handle.write(content + "\n")


def load_fingerprint_vocabulary(path):
    """Load a JSON vocabulary and reject incompatible versions or edited mappings."""
    with Path(path).open(encoding="utf-8") as handle:
        return _validate_vocabulary(json.load(handle))


def _vocabulary_lookup(vocabulary):
    lookup = {head: defaultdict(list) for head in _THRESHOLDS}
    for head in _THRESHOLDS:
        for position, feature in enumerate(vocabulary["heads"][head]["features"]):
            lookup[head][tuple(feature[:-2])].append((feature[-2], position))
    return lookup


def _encode_structure_features(raw, lookup):
    """Keep only positive indices, ignoring environments absent from the vocabulary."""
    values, unrepresented = { _BINARY: raw[_BINARY]}, {}
    for head, counts in _head_counts(raw).items():
        active = []
        missing = 0
        for identity, count in counts.items():
            entries = lookup[head].get(identity)
            if entries is None:
                missing += 1
                continue
            active.extend(position for threshold, position in entries if count >= threshold)
        array = np.asarray(sorted(active), dtype=np.uint32)
        array.setflags(write=False)
        values[head] = array
        unrepresented[head] = missing
    return values, unrepresented


def build_fingerprints(
    df: pd.DataFrame,
    *,
    vocabulary: dict | None = None,
    exclude_inchikey14=None,
    min_structure_frequency: int = 20,
    smiles_column: str = "cleaned_smiles",
    key_column: str = "cleaned_inchikey14",
    show_progress: bool = True,
    verbose: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Append four fingerprints, returning retained spectrum rows and SMILES issues.

    Parameters
    ----------
    df : pandas.DataFrame
        Already standardized structures, one spectrum per row. Parse each exact
        smiles_column string once. No re-canonicalization, mass calculation or
        structure charge filtering is performed. Input values/order are untouched.
    vocabulary : dict or None, default None
        None fits a training vocabulary from this df. A supplied vocabulary is
        frozen: validation/candidate structures cannot change its bits or counts.
        Only fitting requires key_column. Never fit on validation/candidate rows.
    exclude_inchikey14 : iterable of str or None
        During fitting, exclude whole keys from frequency statistics only; still
        produce output labels for their rows. This is not a train/validation split.
        With a frozen vocabulary this argument must be None.
    min_structure_frequency : int, default 20
        Fit each (environment, count threshold) bit if at least this many unique
        keys satisfy it. Within one key use max counts across SMILES variants,
        never their sum. Frozen mode uses the value saved in the vocabulary.
    smiles_column, key_column : str
        Default cleaned_smiles and cleaned_inchikey14. In fit mode invalid keys
        or one identical SMILES associated with different keys exclude that SMILES
        group and are audited. Different SMILES sharing one key are allowed.
    show_progress, verbose : bool, default True
        Show extraction/fitting/encoding progress, then print spectrum/SMILES
        totals, vocabulary dimensions, positive-bit and zero-label statistics.

    Returns
    -------
    df_result : pandas.DataFrame
        Copy of retained input rows with exactly four new columns:
        fingerprint_morgan2048: 256 packed bytes, bitorder='big', radius=2;
        fingerprint_morgan_r0_2: count thresholds 1,2,4 for radii 0-2;
        fingerprint_morgan_r3: thresholds 1,2 for radius exactly 3;
        fingerprint_atom_pair: thresholds 1,2,4,8, 2D distance 1-30 bonds.
        The last three cells are sorted unique uint32 indices of positive bits,
        NOT dense 0/1 vectors or raw RDKit IDs. Complete dimensions are in the
        vocabulary. Same-SMILES rows share immutable/read-only fingerprint cells.
        attrs['fingerprint_vocabulary'] holds the reusable JSON-compatible mapping;
        attrs['fingerprint_summary'] holds this call's counters. Existing attrs
        and columns are retained. Existing output columns are never overwritten.
    df_issues : pandas.DataFrame
        One row per failed input SMILES, with all row_positions and original
        row_indices. Any of the four heads failing removes all rows for that
        SMILES. events identifies the failed head and cause; no zero substitute.

    Notes
    -----
    Morgan uses includeChirality=False, includeRedundantEnvironments=False and
    default connectivity/bond invariants. One radius=3 call supplies all Morgan
    heads: bitInfo occurrences are counted by (radius, sparse ID); r<=2 IDs are
    folded modulo 2048 only for the legacy head. Sparse Morgan IDs can still hash
    collide. AtomPair uses default atom types, no chirality and unordered pairs.

    A zero learned-head vector is valid, including empty r=3 environments or
    no represented vocabulary features. An empty fitted head is reported with
    dimension zero; it cannot be used as a model output head without changing
    the training data/threshold or omitting that head. Unknown environments are
    ignored and counted, never assigned a shared unknown bit. BCE still needs
    both positive and zero labels after batch expansion.

    No files are automatically read or written. Save/load the vocabulary only
    through explicit calls. The saved RDKit version, parameters and checksum must
    match when reusing it. MemoryError and process interruptions are not swallowed.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")
    if not df.columns.is_unique:
        raise ValueError("Input column names must be unique.")
    if not isinstance(smiles_column, str) or not isinstance(key_column, str):
        raise TypeError("smiles_column and key_column must be strings.")
    fitting = vocabulary is None
    split_metadata = df.attrs.get("fingerprint_split", {})
    if fitting and isinstance(split_metadata, dict) and split_metadata.get("role") in (
        "test", "final_validation", "excluded"
    ):
        raise ValueError("Fit the vocabulary on df_train only; pass its frozen vocabulary for other splits.")
    required = {smiles_column, key_column} if fitting else {smiles_column}
    if not required.issubset(df.columns):
        raise ValueError(f"Required columns are missing: {sorted(required.difference(df.columns))}.")
    if set(_COLUMNS).intersection(df.columns):
        raise ValueError("Fingerprint output columns already exist; refusing to overwrite.")
    if (isinstance(min_structure_frequency, (bool, np.bool_))
            or not isinstance(min_structure_frequency, Integral) or min_structure_frequency < 1):
        raise ValueError("min_structure_frequency must be a positive integer.")
    if not isinstance(show_progress, bool) or not isinstance(verbose, bool):
        raise TypeError("show_progress and verbose must be boolean.")
    if not fitting and exclude_inchikey14 is not None:
        raise ValueError("A frozen vocabulary cannot be refitted with new exclusions.")
    excluded = set()
    if exclude_inchikey14 is not None:
        if isinstance(exclude_inchikey14, (str, bytes)):
            raise TypeError("exclude_inchikey14 must be a collection of structure keys, not one string.")
        for key in exclude_inchikey14:
            if not _valid_key(key):
                raise ValueError(f"Invalid exclusion InChIKey14: {key!r}.")
            excluded.add(key)
    if not fitting:
        vocabulary = _validate_vocabulary(vocabulary)

    groups = {}
    keys = df[key_column].to_numpy(copy=False) if fitting else None
    for position, smiles in enumerate(df[smiles_column].to_numpy(copy=False)):
        identity, display = _smiles_group(smiles)
        if identity not in groups:
            groups[identity] = {"smiles": smiles, "display": display, "positions": [],
                                "keys": set(), "invalid_key": False, "events": [], "raw": None}
        record = groups[identity]
        record["positions"].append(position)
        if fitting:
            if _valid_key(keys[position]):
                record["keys"].add(keys[position])
            else:
                record["invalid_key"] = True
    records = list(groups.values())
    del groups
    morgan, atom_pair = _generators()
    for record in tqdm(records, desc="Calculate unique fingerprints", unit="SMILES", disable=not show_progress):
        if fitting:
            if record["invalid_key"]:
                record["events"].append(_event("input", "invalid_structure_key", "Structure keys must contain 14 uppercase letters."))
            if len(record["keys"]) > 1:
                record["events"].append(_event("input", "conflicting_structure_keys", "Identical SMILES has different structure keys."))
            if record["events"]:
                continue
            record["key"] = next(iter(record["keys"]))
        try:
            raw = _calculate_structure_features(record["smiles"], morgan, atom_pair)
            _validate_raw_features(raw)
            record["raw"] = raw
        except MemoryError:
            raise
        except _FingerprintError as exc:
            record["events"].extend(exc.events)
        except Exception as exc:
            record["events"].append(_event("all", "fingerprint_generation_failed", exc))

    # An encoding failure excludes the entire SMILES, including its fit support.
    # Refit survivors if needed so a dropped structure cannot affect the mapping.
    refits = 0
    while True:
        if fitting:
            vocabulary = _fit_vocabulary(records, excluded, int(min_structure_frequency), show_progress)
        lookup = _vocabulary_lookup(vocabulary)
        new_failures = 0
        for record in tqdm(records, desc="Encode fingerprint labels", unit="SMILES", disable=not show_progress):
            if record["events"]:
                continue
            try:
                values, unrepresented = _encode_structure_features(record["raw"], lookup)
                if (set(values) != set(_COLUMNS) or not isinstance(values[_BINARY], bytes)
                        or len(values[_BINARY]) != 256):
                    raise ValueError("Encoded fingerprints must contain all four heads and 256 Morgan bytes.")
                for head in _THRESHOLDS:
                    indices = values[head]
                    if (not isinstance(indices, np.ndarray) or indices.dtype != np.dtype(np.uint32)
                            or indices.ndim != 1
                            or (len(indices) and (int(indices[-1]) >= vocabulary["heads"][head]["n_bits"]
                                                 or not np.all(indices[1:] > indices[:-1])))):
                        raise ValueError(f"Invalid positive-bit indices for {head}.")
                    indices.setflags(write=False)
                record["encoded"] = values
                record["unrepresented"] = unrepresented
            except MemoryError:
                raise
            except Exception as exc:
                record["events"].append(_event("all", "fingerprint_encoding_failed", exc))
                record["raw"] = None
                record.pop("encoded", None)
                new_failures += 1
        if not fitting or not new_failures:
            break
        refits += 1

    encoded_columns = {name: np.empty(len(df), dtype=object) for name in _COLUMNS}
    kept = np.zeros(len(df), dtype=bool)
    heads = {name: {"n_bits": vocabulary["heads"][name]["n_bits"], "zero_unique_smiles": 0,
                    "zero_spectra": 0, "on_bits_total_unique_smiles": 0,
                    "unrepresented_environment_types_sum": 0} for name in _COLUMNS}
    valid_unique = 0
    for record in records:
        if record["events"]:
            continue
        values, unrepresented = record.pop("encoded"), record.pop("unrepresented")
        valid_unique += 1
        for head in _COLUMNS:
            value = values[head]
            n_on = (int(np.unpackbits(np.frombuffer(value, dtype=np.uint8)).sum())
                    if head == _BINARY else len(value))
            heads[head]["on_bits_total_unique_smiles"] += n_on
            heads[head]["zero_unique_smiles"] += int(n_on == 0)
            heads[head]["zero_spectra"] += len(record["positions"]) if n_on == 0 else 0
            heads[head]["unrepresented_environment_types_sum"] += unrepresented.get(head, 0)
            for position in record["positions"]:
                encoded_columns[head][position] = value
        kept[record["positions"]] = True
        record["raw"] = None  # Release raw count arrays once final labels exist.

    issues, issue_counts = [], Counter()
    for record in records:
        if not record["events"]:
            continue
        issue_types = list(dict.fromkeys(item["issue_type"] for item in record["events"]))
        issue_counts.update(issue_types)
        issues.append({"smiles": record["display"], "row_positions": record["positions"],
                       "row_indices": df.index.take(record["positions"]).tolist(),
                       "n_spectra": len(record["positions"]), "action": "drop",
                       "issue_types": issue_types, "events": record["events"]})
    result = df.iloc[np.flatnonzero(kept)].copy()
    for head in _COLUMNS:
        result[head] = encoded_columns[head][kept]
        heads[head]["mean_on_bits_per_unique_smiles"] = heads[head]["on_bits_total_unique_smiles"] / valid_unique if valid_unique else 0.0
    df_issues = pd.DataFrame(issues, columns=_ISSUE_COLUMNS)
    df_issues["n_spectra"] = df_issues["n_spectra"].astype(np.int64)
    summary = {
        "mode": "fit" if fitting else "transform", "input_spectra": len(df),
        "output_spectra": len(result), "dropped_spectra": len(df) - len(result),
        "input_unique_smiles": len(records), "retained_unique_smiles": valid_unique,
        "dropped_unique_smiles": len(records) - valid_unique,
        "retained_fraction_of_initial": len(result) / len(df) if len(df) else 0.0,
        "vocabulary_id": vocabulary["vocabulary_id"], "fit_summary": deepcopy(vocabulary["fit_summary"]),
        "min_structure_frequency": vocabulary["min_structure_frequency"], "heads": heads,
        "issue_unique_smiles_counts": dict(issue_counts),
        "vocabulary_refits_after_encoding_errors": refits,
        "empty_vocabulary_heads": [head for head in _THRESHOLDS if heads[head]["n_bits"] == 0],
    }
    result.attrs["fingerprint_vocabulary"] = vocabulary
    result.attrs["fingerprint_summary"] = summary
    if verbose:
        print(f"Fingerprints ({summary['mode']}): {len(df):,} -> {len(result):,} spectra; "
              f"dropped {summary['dropped_spectra']:,}; retained {summary['retained_fraction_of_initial']:.2%}.")
        print(f"Unique SMILES: {len(records):,} -> {valid_unique:,}; "
              f"vocabulary fitted on {vocabulary['fit_summary']['n_structures']:,} structure keys, "
              f"minimum support {vocabulary['min_structure_frequency']:,}.")
        print(f"Excluded from fitting: {vocabulary['fit_summary']['excluded_structure_keys']:,} keys; "
              "exclusion alone does not remove output rows.")
        print(pd.DataFrame([{"head": head, "bits": values["n_bits"],
                             "mean_on/SMILES": round(values["mean_on_bits_per_unique_smiles"], 2),
                             "zero_SMILES": values["zero_unique_smiles"], "zero_spectra": values["zero_spectra"]}
                            for head, values in heads.items()]).to_string(index=False))
        if summary["empty_vocabulary_heads"]:
            print("Empty learned heads (not trainable): " + ", ".join(summary["empty_vocabulary_heads"]))
        for issue, count in sorted(issue_counts.items()):
            print(f"  {issue}: {count:,} unique SMILES")
    return result, df_issues


def split_fingerprint_data(
    df: pd.DataFrame,
    *,
    test_size: float = 0.05,
    seed: int = 42,
    key_column: str = "cleaned_inchikey14",
    source_column: str = "ingest_lib",
    final_validation_lib: str = "enveda-np-examples",
    verbose: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Move one source to final validation, then split all remaining structures.

    Parameters
    ----------
    df : pandas.DataFrame
        One spectrum per row with valid structure keys and source names. Original
        columns, index labels and attrs are retained; the input is not modified.
    test_size : float, default 0.05
        Fraction of eligible unique keys assigned to the test set. The number of
        test keys is rounded up; at least one train key and one test key must remain.
    seed : int, default 42
        Nonnegative random seed. Sort unique keys before sampling so the structure
        assignment does not depend on the source library's original row order.
    key_column, source_column : str
        Default cleaned_inchikey14 and ingest_lib. Missing/malformed keys or source
        values raise an error for the entire call rather than silently losing rows.
    final_validation_lib : str, default 'enveda-np-examples'
        Move only rows from this source to final validation. Other-source spectra
        with the same keys remain eligible for the train/test split. Consequently
        final validation can contain structures also present in train or test.
        If the source is absent, the final-validation output is empty.
    verbose : bool, default True
        Print spectrum and unique-key counts and the separation checks.

    Returns
    -------
    df_train, df_test, df_final_validation : pandas.DataFrame
        Three copies, each globally shuffled with original index labels preserved.
        Train/test keys are mutually disjoint. Final-validation overlap is allowed
        and reported separately. Each input row appears exactly once across the
        three outputs, even if its
        index label is duplicated. attrs['fingerprint_split'] records the role,
        shared split_id, configuration and summary. No fingerprint is calculated
        and no vocabulary is fitted; call build_fingerprints on df_train afterward.

    Notes
    -----
    The split_id hashes key assignments and configuration, not the full data or
    shuffled row order. Identical inputs and parameters reproduce the same result.
    All variants of a structure key stay together within the remaining train/test
    data. Source-based final validation is the intentional exception; it is not a
    structure-disjoint validation set. No other-source overlap rows are removed.
    No files are read or written and no existing fingerprint columns are changed.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")
    if not df.columns.is_unique:
        raise ValueError("Input column names must be unique.")
    if (not isinstance(key_column, str) or not key_column.strip()
            or not isinstance(source_column, str) or not source_column.strip()):
        raise TypeError("key_column and source_column must be nonempty strings.")
    if key_column == source_column:
        raise ValueError("key_column and source_column must refer to different columns.")
    required = {key_column, source_column}
    if not required.issubset(df.columns):
        raise ValueError(f"Required columns are missing: {sorted(required.difference(df.columns))}.")
    if (isinstance(test_size, (bool, np.bool_))
            or not isinstance(test_size, (int, float, np.integer, np.floating))
            or not np.isfinite(test_size) or not 0 < test_size < 1):
        raise ValueError("test_size must be a finite number strictly between 0 and 1.")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("seed must be a nonnegative integer.")
    if not isinstance(final_validation_lib, str) or not final_validation_lib.strip():
        raise ValueError("final_validation_lib must be a nonempty string.")
    if not isinstance(verbose, bool):
        raise TypeError("verbose must be boolean.")

    keys = df[key_column].to_numpy(copy=False)
    sources = df[source_column].to_numpy(copy=False)
    invalid_keys = [position for position, key in enumerate(keys) if not _valid_key(key)]
    if invalid_keys:
        raise ValueError(f"Invalid structure keys at input row positions {invalid_keys[:10]}; "
                         f"{len(invalid_keys)} invalid rows. Keys must contain 14 uppercase letters.")
    invalid_sources = [position for position, source in enumerate(sources)
                       if not isinstance(source, str) or not source.strip()]
    if invalid_sources:
        raise ValueError(f"Invalid source names at input row positions {invalid_sources[:10]}; "
                         f"{len(invalid_sources)} invalid rows. Sources must be nonempty strings.")

    all_keys = set(keys)
    library_mask = sources == final_validation_lib
    final_keys = set(keys[library_mask])
    final_key_mask = df[key_column].isin(final_keys).to_numpy(dtype=bool)
    overlap_mask = final_key_mask & ~library_mask
    overlap_keys = set(keys[overlap_mask])
    eligible_keys = sorted(set(keys[~library_mask]))
    if len(eligible_keys) < 2:
        raise ValueError("At least two eligible structure keys must remain after moving the final-library rows.")
    n_test = int(np.ceil(len(eligible_keys) * float(test_size)))
    if not 1 <= n_test < len(eligible_keys):
        raise ValueError("test_size leaves an empty train or test set after rounding the number of test keys up.")

    rng = np.random.default_rng(int(seed))
    permuted_keys = rng.permutation(np.asarray(eligible_keys, dtype=object))
    test_keys, train_keys = set(permuted_keys[:n_test]), set(permuted_keys[n_test:])
    masks = {
        "train": ~library_mask & df[key_column].isin(train_keys).to_numpy(dtype=bool),
        "test": ~library_mask & df[key_column].isin(test_keys).to_numpy(dtype=bool),
        "final_validation": library_mask,
    }
    role_keys = {role: set(keys[mask]) for role, mask in masks.items()}
    disjoint = not (role_keys["train"] & role_keys["test"])
    coverage = sum(mask.astype(np.uint8) for mask in masks.values())
    partitioned = bool(np.all(coverage == 1))
    if not disjoint or not partitioned:
        raise RuntimeError("Internal split validation failed: structure leakage or missing/duplicated input rows.")

    config = {
        "seed": int(seed), "test_size": float(test_size),
        "key_column": key_column, "source_column": source_column,
        "final_validation_lib": final_validation_lib,
    }
    split_id = hashlib.sha256(_json_payload({
        "config": config, "key_assignments": {role: sorted(values) for role, values in role_keys.items()},
    }).encode("utf-8")).hexdigest()
    summary = {
        "input_spectra": len(df), "input_structure_keys": len(all_keys),
        "eligible_structure_keys": len(eligible_keys),
        "test_structure_fraction": n_test / len(eligible_keys),
        "final_validation_library_spectra": int(library_mask.sum()),
        "final_validation_library_structure_keys": len(final_keys),
        "other_source_overlap_spectra": int(overlap_mask.sum()),
        "other_source_overlap_structure_keys": len(overlap_keys),
        "train_test_keys_disjoint": disjoint,
        "final_validation_train_shared_keys": len(role_keys["final_validation"] & role_keys["train"]),
        "final_validation_test_shared_keys": len(role_keys["final_validation"] & role_keys["test"]),
        "input_rows_partitioned_exactly_once": partitioned,
    }
    outputs = []
    for role, mask in masks.items():
        summary[f"{role}_spectra"] = int(mask.sum())
        summary[f"{role}_structure_keys"] = len(role_keys[role])
    for role, mask in masks.items():
        positions = rng.permutation(np.flatnonzero(mask))
        output = df.iloc[positions].copy()
        output.attrs["fingerprint_split"] = {
            "role": role, "split_id": split_id, **config, "summary": deepcopy(summary),
        }
        outputs.append(output)
    if verbose:
        print(f"Structure split: {len(df):,} spectra; {len(all_keys):,} keys; "
              f"final library {final_validation_lib!r} (source rows only).")
        print(pd.DataFrame([
            {"role": role, "spectra": summary[f"{role}_spectra"],
             "structure_keys": summary[f"{role}_structure_keys"]}
            for role in masks
        ]).to_string(index=False))
        print(f"Other-source overlap: {summary['other_source_overlap_spectra']:,} spectra / "
              f"{summary['other_source_overlap_structure_keys']:,} keys. "
              f"Final/train shared keys: {summary['final_validation_train_shared_keys']:,}; "
              f"final/test shared keys: {summary['final_validation_test_shared_keys']:,}. "
              "Train/test keys are disjoint; every input row is assigned exactly once.")
    return tuple(outputs)
