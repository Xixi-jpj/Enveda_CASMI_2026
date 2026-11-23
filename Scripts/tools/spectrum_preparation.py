"""Audit in-memory spectra and prepare labels and candidates for training."""

from collections import Counter
from copy import deepcopy
from itertools import islice
import math
from numbers import Integral, Real
import re

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from .spectrum_candidates import MassCandidatePool
from .spectrum_inputs import _SPECTRUM_ISSUE_COLUMNS, _spectrum_config_signature


_TRAINING_ISSUE_COLUMNS = (*_SPECTRUM_ISSUE_COLUMNS, "split")


def _audit_all_libs_training_frame(
    source: pd.DataFrame, split: str, config: dict, audit_batch_size: int,
    mass_cache: dict, *, show_progress: bool,
) -> dict:
    """Audit bounded batches and retain each spectrum's packed label variant."""
    from .spectrum_inputs import _dataframe_source_identity, iter_dataframe_batches

    source_name = f"<DataFrame:{split}>"
    identity = _dataframe_source_identity(source)
    positions, row_indices, keys, target_ids, precursors, adducts = [], [], [], [], [], []
    labels, lookup, structure_counts = {}, {}, Counter()
    variant_keys, variant_counts, smiles_by_target = [], [], []
    issue_frames, records, input_keys = [], [], set()

    def issue(position, row, field, code, message, *, blocking):
        key = row["canonicalize_inchikey14"]
        records.append(_training_data_issue(
            source_name, split, field, code, message, position=position,
            row_index=source.index[position], key=key if isinstance(key, str) else None,
            blocking=blocking,
        ))

    metadata_columns = [
        "canonicalize_inchikey14", "canonicalize_smiles", "canonicalize_exact_mass",
        "fingerprint", "precursor_mz", "adduct",
    ]
    batches = iter_dataframe_batches(
        source, config, batch_size=audit_batch_size, include_targets=True, sampling="all",
    )
    offset = 0
    try:
        with tqdm(
            total=len(source), desc=f"Prepare {split}", unit="spectrum",
            dynamic_ncols=True, mininterval=0.5, disable=not show_progress,
        ) as progress:
            for batch in batches:
                if not batch["df_issues"].empty:
                    frame = batch["df_issues"].copy()
                    frame["path"] = source_name
                    issue_frames.append(frame.assign(split=split))
                stop = min(offset + audit_batch_size, len(source))
                valid_metadata = {}
                # Check metadata even on rows with bad peaks, so failures cannot
                # hide cross-split identities or contradictory structure masses.
                rows = source.iloc[offset:stop][metadata_columns].itertuples(index=False, name=None)
                for position, values in zip(range(offset, stop), rows):
                    row = dict(zip(metadata_columns, values))
                    key, smiles, mass, packed = values[:4]
                    valid = True
                    if not isinstance(key, str) or re.fullmatch(r"[A-Z]{14}", key) is None:
                        issue(position, row, "canonicalize_inchikey14", "invalid_structure_key",
                              "A nonmissing 14-letter uppercase structure key is required.", blocking=True)
                        valid = False
                    else:
                        input_keys.add(key)
                    smiles_valid = isinstance(smiles, str) and bool(smiles.strip()) and smiles == smiles.strip()
                    if not smiles_valid:
                        issue(position, row, "canonicalize_smiles", "invalid_canonical_smiles",
                              "A nonempty, whitespace-trimmed canonical SMILES string is required.", blocking=True)
                        valid = False
                    mass_valid = (
                        not isinstance(mass, bool) and isinstance(mass, Real)
                        and np.isfinite(mass) and mass > 0
                    )
                    if not mass_valid:
                        issue(position, row, "canonicalize_exact_mass", "invalid_exact_mass",
                              "Previously calculated exact mass must be finite and positive.", blocking=True)
                        valid = False
                    if smiles_valid and mass_valid:
                        mass = float(mass)
                        if smiles in mass_cache and not np.isclose(mass_cache[smiles][0], mass, rtol=0, atol=1e-8):
                            issue(position, row, "canonicalize_exact_mass", "inconsistent_smiles_mass",
                                  f"The same canonical SMILES has masses {mass_cache[smiles][0]:.12g} and {mass:.12g} Da (tolerance 1e-8 Da).",
                                  blocking=True)
                            valid = False
                        else:
                            mass_cache.setdefault(smiles, (mass, None))
                    if not isinstance(packed, bytes) or len(packed) != 256:
                        issue(position, row, "fingerprint", "invalid_packed_fingerprint",
                              "Expected a 256-byte Morgan fingerprint packed with bitorder='big'.", blocking=False)
                        valid = False
                    if valid:
                        valid_metadata[position] = row

                for position in batch["file_positions"]:
                    if position not in valid_metadata:
                        continue
                    row = valid_metadata[position]
                    key, packed = row["canonicalize_inchikey14"], row["fingerprint"]
                    pair = (key, packed)
                    target_id = lookup.get(pair)
                    if target_id is None:
                        target_id = len(labels)
                        lookup[pair] = target_id
                        labels[target_id] = packed
                        variant_keys.append(key)
                        variant_counts.append(0)
                        smiles_by_target.append(set())
                    variant_counts[target_id] += 1
                    structure_counts[key] += 1
                    smiles_by_target[target_id].add(row["canonicalize_smiles"])
                    positions.append(int(position))
                    row_indices.append(source.index[position])
                    keys.append(key)
                    target_ids.append(target_id)
                    precursors.append(float(row["precursor_mz"]))
                    adducts.append(row["adduct"])
                progress.update(stop - offset)
                offset = stop
    finally:
        batches.close()
    if offset != len(source):
        raise RuntimeError("DataFrame audit did not visit every input row.")
    if _dataframe_source_identity(source) != identity:
        raise ValueError(f"The {split} DataFrame changed during preparation; prepare it again.")

    index = pd.DataFrame({
        "file_position": pd.Series(positions, dtype="int64"),
        "row_index": pd.Series(row_indices, dtype=object),
        "canonicalize_inchikey14": pd.Series(keys, dtype=object),
        "target_id": pd.Series(target_ids, dtype="int64"),
        "precursor_mz": pd.Series(precursors, dtype="float64"),
        "adduct": pd.Series(adducts, dtype=object),
    })
    index.attrs["source_dataframe"] = identity
    smiles_lists = [sorted(values) for values in smiles_by_target]
    masses = [sorted({mass_cache[value][0] for value in values}) for values in smiles_lists]
    variants = pd.DataFrame({
        "target_id": pd.Series(range(len(labels)), dtype="int64"),
        "canonicalize_inchikey14": pd.Series(variant_keys, dtype=object),
        "n_spectra": pd.Series(variant_counts, dtype="int64"),
        "structure_fraction": pd.Series(
            [count / structure_counts[key] for key, count in zip(variant_keys, variant_counts)], dtype="float64",
        ),
        "canonicalize_smiles_list": pd.Series(smiles_lists, dtype=object),
        "exact_masses": pd.Series(masses, dtype=object),
        "exact_mass": pd.Series([values[0] if len(values) == 1 else np.nan for values in masses], dtype="float64"),
    })
    if not labels:
        records.append(_training_data_issue(
            source_name, split, "canonicalize_inchikey14", "empty_training_split",
            "No valid labeled structures remain in this split.", blocking=True,
        ))
    if records:
        issue_frames.append(pd.DataFrame(records, columns=_TRAINING_ISSUE_COLUMNS))
    issues = (
        pd.concat(issue_frames, ignore_index=True).reindex(columns=_TRAINING_ISSUE_COLUMNS)
        if issue_frames else pd.DataFrame(columns=_TRAINING_ISSUE_COLUMNS)
    )
    return {
        "index": index, "targets": labels, "variants": variants, "issues": issues,
        "input_keys": input_keys,
        "summary": {
            "n_rows": len(source), "n_valid_spectra": len(index),
            "n_structures": len(structure_counts), "n_target_variants": len(labels),
            "n_multitarget_structures": int(variants["canonicalize_inchikey14"].value_counts().gt(1).sum()),
            "n_skipped": len(source) - len(index),
        },
    }


def prepare_spectrum_training(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    config: dict | None = None,
    *,
    audit_batch_size: int = 256,
    show_progress: bool = True,
) -> dict:
    """Prepare DataFrame spectra for the existing Transformer training helpers.

    Parameters
    ----------
    df_train, df_test : pandas.DataFrame
        Split tables returned by split_all_libs_by_structure. Required model
        columns are ms2_mzs, ms2_normalized_intensities, precursor_mz, adduct,
        ionization_mode and collision_energy_ev. Structure columns are
        canonicalize_inchikey14, canonicalize_smiles and
        canonicalize_exact_mass. fingerprint must contain 256-byte bytes
        packed with bitorder='big'. Base-peak columns are ignored and omitted
        from retained sources. Test spectra act as validation (split='val')
        in the existing training and model-selection helpers.
    config : dict or None, default None
        Version-4 feature configuration fitted only on training data. None
        calls fit_feature_config(df_train); the test data never extends the
        adduct vocabulary. An explicitly provided configuration is validated
        and copied. An empty training table cannot fit a configuration.
    audit_batch_size : int, default 256
        Maximum spectrum rows per input-validation batch. This is not the
        optimizer batch size. Unpacked labels and peak tensors are bounded
        by this value; the complete fingerprint column is never unpacked.
    show_progress : bool, default True
        Display input-audit and candidate-coverage tqdm progress bars.

    Returns
    -------
    prepared : dict
        Compatible with fit_spectrum_transformer, train_spectrum_epoch and
        validate_spectrum_model. preparation_version is 5, source_type is
        'dataframe', and train_source/val_source retain in-memory input
        tables. No source-file paths or temporary Parquet files are needed.
        feature_version is 4, excluding base-peak intensity and its missing
        flag while optionally retaining peak count. Old configurations,
        preparations and models must be recreated together. All
        tables use canonicalize_inchikey14. Candidate/variant tables collect
        per-row canonicalize_smiles into canonicalize_smiles_list; input
        columns are not renamed or modified.

        train_index/val_index associate every accepted spectrum's original
        zero-based DataFrame position (file_position), index label, structure
        key and target_id. Duplicate index labels are supported. Each
        (structure key, packed fingerprint) has its own label variant in
        train_targets/val_targets and train_variants/val_variants. Label
        caches remain packed. Different labels within a key are allowed.

        bit_frequencies and df_bit_statistics use training labels only,
        weighting each structure equally and its variants by spectrum count.
        They initialize output bias; no pos_weight is introduced. The mass
        candidate pool retains all train/val (key, label, mass) variants;
        validation structures cannot be training negatives. Existing 10-ppm
        retrieval and nontrivial-query MRR@25 selection are preserved.

        df_issues collects spectrum and structural-metadata issues; ready is
        False if any action is block_training. summary reports rows, accepted
        spectra, structures and variants per split. ranking_summary reports
        candidate coverage. config is the shared feature configuration.

    Notes
    -----
    Already calculated canonicalize_exact_mass is reused, not recomputed
    with RDKit. Nonfinite/nonpositive masses, invalid structure keys/SMILES
    strings, conflicting masses for the same SMILES (absolute tolerance
    1e-8 Da), cross-split keys, empty usable splits and no nontrivial validation
    queries block training. Missing required columns or invalid parameters
    raise directly. Ordinary bad spectrum inputs or malformed packed labels
    are excluded with issue records; failed labels are never replaced by zero.
    Cross-split checking also includes valid keys on rejected input rows.
    needs_review records are not filtered merely because of their status.

    Structure masses support the primary offline retrieval metric only;
    secondary observed masses are still derived from precursor_mz/adduct.
    No structure labels or exact masses become model input features. Source,
    instrument and low-resolution flags do not change model inputs or row
    eligibility. No further cleaning, repartitioning or augmentation occurs.

    Only needed columns are retained in private DataFrame copies; nested peak
    arrays are shared to avoid duplicating the full dataset. Inputs must not
    be mutated while preparing or using these sources. A streaming content
    hash detects source-content changes before training/validation; changed
    sources must be prepared again. This scan adds work at entry to an epoch
    or validation but does not create a full copy of the peak arrays. This
    function neither starts training nor writes files, models or checkpoints.
    """
    from .spectrum_inputs import (
        _SPECTRUM_INPUT_COLUMNS, _dataframe_source_identity,
        _validate_spectrum_metadata_config, fit_feature_config,
    )

    if isinstance(audit_batch_size, bool) or not isinstance(audit_batch_size, Integral) or audit_batch_size < 1:
        raise ValueError("audit_batch_size must be a positive integer.")
    if not isinstance(show_progress, bool):
        raise TypeError("show_progress must be a boolean.")
    required = [
        *_SPECTRUM_INPUT_COLUMNS, "fingerprint", "canonicalize_inchikey14",
        "canonicalize_smiles", "canonicalize_exact_mass",
    ]
    sources = {}
    for split, frame in (("train", df_train), ("val", df_test)):
        if not isinstance(frame, pd.DataFrame):
            raise TypeError(f"{split} input must be a pandas DataFrame.")
        if not frame.columns.is_unique:
            raise ValueError(f"{split} DataFrame column names must be unique.")
        missing = [name for name in required if name not in frame]
        if missing:
            raise KeyError(f"Missing {split} columns: {missing}")
        saved_config = frame.attrs.get("fingerprint_config")
        if saved_config is not None:
            expected = {
                "fp_size": 2048, "radius": 2, "include_chirality": False,
                "count_simulation": False, "bitorder": "big",
                "storage": "packed_bytes", "packed_size_bytes": 256,
            }
            if not isinstance(saved_config, dict) or any(saved_config.get(name) != value for name, value in expected.items()):
                raise ValueError(f"{split} fingerprint_config does not describe the supported packed Morgan labels.")
        source = frame[required].copy()
        source.attrs = {}
        sources[split] = source

    feature_config = fit_feature_config(df_train) if config is None else deepcopy(config)
    _validate_spectrum_metadata_config(feature_config)
    mass_cache = {}
    train = _audit_all_libs_training_frame(
        sources["train"], "train", feature_config, int(audit_batch_size), mass_cache,
        show_progress=show_progress,
    )
    val = _audit_all_libs_training_frame(
        sources["val"], "val", feature_config, int(audit_batch_size), mass_cache,
        show_progress=show_progress,
    )
    _attach_observed_masses("<DataFrame:val>", val)
    for split, part in (("train", train), ("val", val)):
        if _dataframe_source_identity(sources[split]) != part["index"].attrs["source_dataframe"]:
            raise ValueError(f"The {split} DataFrame changed during preparation; prepare it again.")
    prepared = _assemble_spectrum_preparation(
        train, val, feature_config, mass_cache,
        train_name="<DataFrame:train>", val_name="<DataFrame:val>",
        show_progress=show_progress, raw_overlap=train["input_keys"] & val["input_keys"],
    )
    prepared.update(
        preparation_version=5, source_type="dataframe",
        train_source=sources["train"], val_source=sources["val"],
        input_schema={
            "structure_key": "canonicalize_inchikey14", "smiles": "canonicalize_smiles",
            "exact_mass": "canonicalize_exact_mass", "fingerprint_encoding": "packed_bytes",
            "fingerprint_size": 2048, "packed_size_bytes": 256, "bitorder": "big",
        },
    )
    prepared["ranking_config"]["structure_mass_source"] = "canonicalize_exact_mass"
    return prepared



def _training_data_issue(
    path: str, split: str, field: str, code: str, message: str,
    *, position=None, row_index=None, key=None, blocking: bool = False,
) -> dict:
    """Describe a structure-level problem using the existing issue schema."""
    return {
        "path": path,
        "file_position": position,
        "row_index": row_index,
        "canonicalize_inchikey14": key,
        "field": field,
        "issue_code": code,
        "severity": "error",
        "action": "block_training" if blocking else "skip_spectrum",
        "message": message,
        "split": split,
    }



def _build_candidate_pool(train: dict, val: dict, mass_cache: dict) -> MassCandidatePool:
    """Keep all exact-mass variants, retaining a single row per key/label/mass."""
    records, fingerprints, seen = [], [], set()
    for split, part in (("train", train), ("val", val)):
        counts = part["variants"].groupby("canonicalize_inchikey14")["n_spectra"].sum()
        variant_counts = part["variants"]["canonicalize_inchikey14"].value_counts()
        for variant in part["variants"].sort_values(["canonicalize_inchikey14", "target_id"]).itertuples(index=False):
            packed = part["targets"][int(variant.target_id)]
            by_mass = {}
            for smiles in variant.canonicalize_smiles_list:
                by_mass.setdefault(mass_cache[smiles][0], []).append(smiles)
            for mass, smiles in sorted(by_mass.items()):
                identity = (variant.canonicalize_inchikey14, packed, mass)
                if identity in seen:
                    # Cross-split overlap is already a blocking preparation issue.
                    continue
                seen.add(identity)
                records.append({
                    "canonicalize_inchikey14": variant.canonicalize_inchikey14,
                    "canonicalize_smiles_list": sorted(smiles),
                    "exact_mass": mass, "split": split, "target_id": int(variant.target_id),
                    "n_spectra": int(variant.n_spectra),
                    "structure_spectra": int(counts[variant.canonicalize_inchikey14]),
                    "n_target_variants": int(variant_counts[variant.canonicalize_inchikey14]),
                })
                fingerprints.append(packed)
    columns = [
        "canonicalize_inchikey14", "canonicalize_smiles_list", "exact_mass", "split",
        "target_id", "n_spectra", "structure_spectra", "n_target_variants",
    ]
    frame = pd.DataFrame(records, columns=columns)
    packed = np.frombuffer(b"".join(fingerprints), dtype=np.uint8).reshape(-1, 256)
    return MassCandidatePool(frame, packed)



def _attach_observed_masses(path: str, part: dict) -> None:
    """Record adduct-derived masses for the secondary validation diagnostic."""
    from .spectrum_mass import neutral_mass_from_adduct

    index, records = part["index"], []
    masses = np.full(len(index), np.nan, dtype=np.float64)
    columns = ["file_position", "row_index", "canonicalize_inchikey14", "precursor_mz", "adduct"]
    for i, (position, row_index, key, precursor, adduct) in enumerate(index[columns].itertuples(index=False, name=None)):
        try:
            value = neutral_mass_from_adduct(precursor, adduct)
            if not math.isfinite(value) or value <= 0:
                raise ValueError("Observed neutral mass must be finite and positive.")
            masses[i] = value
        except (TypeError, ValueError) as exc:
            issue = _training_data_issue(
                str(path), "val", "adduct", "invalid_observed_mass", str(exc),
                position=position, row_index=row_index, key=key,
            )
            issue.update(severity="warning", action="skip_observed_mass")
            records.append(issue)
    index["observed_neutral_mass"] = masses
    if records:
        part["issues"] = pd.concat([
            part["issues"], pd.DataFrame(records, columns=_TRAINING_ISSUE_COLUMNS),
        ], ignore_index=True)



def _candidate_coverage(pool: MassCandidatePool, val: dict, *, show_progress: bool) -> dict:
    """Count primary queries with at least two distinct mass-matched keys."""
    val_keys = sorted(set(val["variants"]["canonicalize_inchikey14"]))
    eligible, singletons, missing = 0, 0, 0
    with tqdm(
        total=len(val_keys), desc="Candidate coverage", unit="structure",
        dynamic_ncols=True, mininterval=0.5, disable=not show_progress,
    ) as progress:
        for key in val_keys:
            own_ids = pool.key_to_indices.get(key, np.empty(0, dtype=np.int64))
            masses = np.unique(pool.masses[own_ids])
            candidates = set()
            for mass in masses:
                candidates.update(pool.keys[pool.indices_within(float(mass))])
            if len(candidates) >= 2:
                eligible += 1
            elif len(candidates) == 1:
                singletons += 1
            else:
                missing += 1
            progress.update(1)
    return {
        "n_structures": len(pool.key_to_indices), "n_variants": len(pool),
        "n_val_queries": len(val_keys), "n_val_nontrivial_queries": eligible,
        "n_val_singleton_queries": singletons, "n_val_missing_candidates": missing,
    }



def _assemble_spectrum_preparation(
    train: dict, val: dict, feature_config: dict, mass_cache: dict,
    *, train_name, val_name, show_progress: bool, raw_overlap=(),
) -> dict:
    """Assemble training-label statistics and candidates from audited DataFrames."""
    signature = _spectrum_config_signature(feature_config)
    overlap = sorted(
        (set(train["variants"]["canonicalize_inchikey14"])
         & set(val["variants"]["canonicalize_inchikey14"])) | set(raw_overlap)
    )
    issue_frames = [part["issues"] for part in (train, val) if not part["issues"].empty]
    if overlap:
        issue_frames.append(pd.DataFrame([
            _training_data_issue(
                str(val_name), "val", "canonicalize_inchikey14", "structure_split_overlap",
                "This structure also occurs in the training split; resolve the split overlap "
                "before training or selecting model checkpoints.", key=key, blocking=True,
            )
            for key in overlap
        ], columns=_TRAINING_ISSUE_COLUMNS))
    issues = (
        pd.concat(issue_frames, ignore_index=True).reindex(columns=_TRAINING_ISSUE_COLUMNS)
        if issue_frames else pd.DataFrame(columns=_TRAINING_ISSUE_COLUMNS)
    )

    # Match structure-uniform, spectrum-uniform-within-structure sampling.
    positive_count = np.zeros(2048, dtype=np.float64)
    variant_fractions = train["variants"]["structure_fraction"].to_numpy()
    packed_items = iter(train["targets"].items())
    while packed_chunk := list(islice(packed_items, 1024)):
        ids, values = zip(*packed_chunk)
        packed = np.frombuffer(b"".join(values), dtype=np.uint8).reshape(-1, 256)
        contribution = variant_fractions[np.asarray(ids), None]
        positive_count += (np.unpackbits(packed, axis=1) * contribution).sum(axis=0)
    n_structures = train["summary"]["n_structures"]
    # Roundoff in a sum of fractions must not produce negative counts.
    positive_count = np.clip(positive_count, 0.0, float(n_structures))
    negative_count = n_structures - positive_count
    fraction = positive_count / n_structures if n_structures else np.zeros(2048, dtype=np.float64)
    bit_statistics = pd.DataFrame({
        "bit": np.arange(2048, dtype=np.int64),
        "positive_count": positive_count,
        "negative_count": negative_count,
        "positive_fraction": fraction,
    })
    from rdkit import rdBase

    candidate_pool = _build_candidate_pool(train, val, mass_cache)
    ranking_summary = _candidate_coverage(candidate_pool, val, show_progress=show_progress)
    if not ranking_summary["n_val_nontrivial_queries"]:
        issue = _training_data_issue(
            str(val_name), "val", "candidates", "no_nontrivial_validation_queries",
            "No validation structure has at least two mass-matched candidate keys; MRR model selection is undefined.",
            blocking=True,
        )
        issues = pd.concat([
            issues, pd.DataFrame([issue], columns=_TRAINING_ISSUE_COLUMNS),
        ], ignore_index=True)
    return {
        "preparation_version": 5,
        "source_type": "dataframe",
        "config": feature_config,
        "feature_config_signature": signature,
        "train_index": train["index"],
        "val_index": val["index"],
        "train_targets": train["targets"],
        "val_targets": val["targets"],
        "train_variants": train["variants"],
        "val_variants": val["variants"],
        "df_target_variants": pd.concat([
            train["variants"].assign(split="train"),
            val["variants"].assign(split="val"),
        ], ignore_index=True),
        "bit_frequencies": torch.from_numpy(fraction.astype(np.float32)),
        "df_bit_statistics": bit_statistics,
        "candidate_pool": candidate_pool,
        "df_candidates": candidate_pool.frame,
        "ranking_config": {
            "mass_tolerance_ppm": 10.0,
            "candidate_policy": "max_over_mass_matched_variants",
            "query_mass_source": "structure",
            "rdkit_version": rdBase.rdkitVersion,
        },
        "ranking_summary": ranking_summary,
        "df_issues": issues,
        "ready": not bool(issues["action"].eq("block_training").any()),
        "summary": {"train": train["summary"], "val": val["summary"]},
    }
