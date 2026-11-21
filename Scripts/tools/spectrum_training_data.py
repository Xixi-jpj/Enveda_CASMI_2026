"""Spectrum audits, bit frequencies and exact-mass candidate metadata."""

from copy import deepcopy
from itertools import islice
import math
from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from .cleaning import (
    _SPECTRUM_ISSUE_COLUMNS,
    _spectrum_config_signature,
    _validate_spectrum_metadata_config,
    iter_spectra_batches,
)
from .spectrum_candidates import MassCandidatePool


_TRAINING_ISSUE_COLUMNS = (*_SPECTRUM_ISSUE_COLUMNS, "split")


def _training_data_issue(
    path: str, split: str, field: str, code: str, message: str,
    *, position=None, row_index=None, key=None, blocking: bool = False,
) -> dict:
    """Describe a structure-level problem using the existing issue schema."""
    return {
        "path": path,
        "file_position": position,
        "row_index": row_index,
        "canonicalized_inchikey14": key,
        "field": field,
        "issue_code": code,
        "severity": "error",
        "action": "block_training" if blocking else "skip_spectrum",
        "message": message,
        "split": split,
    }


def _file_identity(path: Path) -> dict:
    """Read the source identity attached to lightweight row indices."""
    stat = path.stat()
    return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _audit_training_split(
    path: Path, split: str, config: dict, read_batch_size: int,
    *, show_progress: bool = True,
) -> dict:
    """Audit one file and associate every row with its own label variant."""
    import pyarrow.parquet as pq

    identity = _file_identity(path)
    with pq.ParquetFile(path) as parquet:
        n_rows = parquet.metadata.num_rows

    positions, row_indices, structure_keys, target_ids = [], [], [], []
    labels, variant_lookup, structure_counts = {}, {}, {}
    variant_keys, variant_counts = [], []
    issue_frames, issue_records = [], []
    batches = iter_spectra_batches(
        path, config, batch_size=read_batch_size,
        read_batch_size=read_batch_size, include_targets=True, sampling="all",
    )
    progress = tqdm(
        total=n_rows, desc=f"Prepare {split}", unit="spectrum",
        dynamic_ncols=True, mininterval=0.5, disable=not show_progress,
    )
    processed_rows = 0
    try:
        for batch in batches:
            if not batch["df_issues"].empty:
                issue_frames.append(batch["df_issues"].assign(split=split))
            targets = batch["targets"].detach().cpu().numpy().astype(np.uint8, copy=False)
            for i, key in enumerate(batch["structure_keys"]):
                position = batch["file_positions"][i]
                row_index = batch["row_indices"][i]
                if not isinstance(key, str) or not key or key != key.strip():
                    issue_records.append(_training_data_issue(
                        str(path), split, "canonicalized_inchikey14", "invalid_structure_key",
                        "Structure training requires a nonempty, whitespace-trimmed string key.",
                        position=position, row_index=row_index,
                    ))
                    continue
                packed = np.packbits(targets[i]).tobytes()
                # A grouping key may legitimately have several fingerprint labels.
                pair = (key, packed)
                target_id = variant_lookup.get(pair)
                if target_id is None:
                    target_id = len(labels)
                    variant_lookup[pair] = target_id
                    labels[target_id] = packed
                    variant_keys.append(key)
                    variant_counts.append(0)
                variant_counts[target_id] += 1
                structure_counts[key] = structure_counts.get(key, 0) + 1
                positions.append(position)
                row_indices.append(row_index)
                structure_keys.append(variant_keys[target_id])
                target_ids.append(target_id)
            # File-order batches include rejected rows in their issue positions.
            # Track positions rather than issue counts: a row may have many issues.
            last_position = max(batch["file_positions"], default=-1)
            issue_positions = batch["df_issues"]["file_position"].dropna()
            if not issue_positions.empty:
                last_position = max(last_position, int(issue_positions.max()))
            completed_rows = max(processed_rows, last_position + 1)
            progress.update(completed_rows - processed_rows)
            processed_rows = completed_rows
    finally:
        try:
            batches.close()
        finally:
            progress.close()

    if _file_identity(path) != identity:
        raise ValueError(f"The {split} spectrum file changed during preparation; audit it again.")

    index = pd.DataFrame({
        "file_position": pd.Series(positions, dtype="int64"),
        "row_index": pd.Series(row_indices, dtype=object),
        "canonicalized_inchikey14": pd.Series(structure_keys, dtype=object),
        "target_id": pd.Series(target_ids, dtype="int64"),
    })
    index.attrs["source_file"] = identity
    variants = pd.DataFrame({
        "target_id": pd.Series(range(len(labels)), dtype="int64"),
        "canonicalized_inchikey14": pd.Series(variant_keys, dtype=object),
        "n_spectra": pd.Series(variant_counts, dtype="int64"),
        "structure_fraction": pd.Series(
            [count / structure_counts[key] for key, count in zip(variant_keys, variant_counts)],
            dtype="float64",
        ),
    })
    if not labels:
        issue_records.append(_training_data_issue(
            str(path), split, "canonicalized_inchikey14", "empty_training_split",
            "No valid labeled structures remain in this split.", blocking=True,
        ))
    if issue_records:
        issue_frames.append(pd.DataFrame(issue_records, columns=_TRAINING_ISSUE_COLUMNS))
    issues = (
        pd.concat(issue_frames, ignore_index=True).reindex(columns=_TRAINING_ISSUE_COLUMNS)
        if issue_frames else pd.DataFrame(columns=_TRAINING_ISSUE_COLUMNS)
    )
    return {
        "index": index,
        "targets": labels,
        "variants": variants,
        "issues": issues,
        "summary": {
            "n_rows": int(n_rows),
            "n_valid_spectra": len(index),
            "n_structures": len(structure_counts),
            "n_target_variants": len(labels),
            "n_multitarget_structures": int(
                variants["canonicalized_inchikey14"].value_counts().gt(1).sum()
            ),
            "n_skipped": int(n_rows) - len(index),
        },
    }


def _attach_structure_metadata(
    path: Path, split: str, part: dict, read_batch_size: int,
    mass_cache: dict, *, show_progress: bool,
) -> None:
    """Read structure/mass metadata without rereading peak or label arrays."""
    import pyarrow.parquet as pq
    from rdkit import Chem, rdBase
    from rdkit.Chem import rdMolDescriptors

    index, variants = part["index"], part["variants"]
    positions = index["file_position"].to_numpy(dtype=np.int64)
    target_ids = index["target_id"].to_numpy(dtype=np.int64)
    keys = index["canonicalized_inchikey14"].to_numpy()
    row_indices = index["row_index"].to_numpy()
    smiles_by_target = {int(i): set() for i in variants["target_id"]}
    precursor_mz = np.full(len(index), np.nan, dtype=np.float64)
    adducts = np.empty(len(index), dtype=object)
    adducts[:] = None
    issues, reported = [], set()

    def report(target_id, field, code, message, row_number=None):
        marker = (target_id, field, code, message)
        if marker in reported:
            return
        reported.add(marker)
        row = row_number
        issues.append(_training_data_issue(
            str(path), split, field, code, message,
            position=None if row is None else int(positions[row]),
            row_index=None if row is None else row_indices[row],
            key=None if row is None else keys[row], blocking=True,
        ))

    with pq.ParquetFile(path) as parquet:
        columns = ["canonicalized_inchikey14", "canonicalized_smiles_list", "precursor_mz", "adduct"]
        missing = set(columns) - set(parquet.schema_arrow.names)
        if missing:
            report(None, "canonicalized_smiles_list", "missing_structure_metadata", f"Missing metadata columns: {sorted(missing)}.")
        else:
            offset, visited = 0, 0
            with tqdm(
                total=parquet.metadata.num_rows, desc=f"Mass metadata {split}",
                unit="spectrum", dynamic_ncols=True, mininterval=0.5,
                disable=not show_progress,
            ) as progress:
                for batch in parquet.iter_batches(batch_size=read_batch_size, columns=columns):
                    stop = offset + batch.num_rows
                    first, last = np.searchsorted(positions, [offset, stop])
                    if last > first:
                        selected = batch.take(positions[first:last] - offset).to_pylist()
                        for row_number, row in zip(range(first, last), selected):
                            target_id = int(target_ids[row_number])
                            visited += 1
                            precursor_mz[row_number] = row["precursor_mz"]
                            adducts[row_number] = row["adduct"]
                            if row["canonicalized_inchikey14"] != keys[row_number]:
                                report(target_id, "canonicalized_inchikey14", "changed_structure_metadata", "Structure metadata no longer matches the audited row.", row_number)
                                continue
                            smiles_list = row["canonicalized_smiles_list"]
                            if not isinstance(smiles_list, list) or not smiles_list:
                                report(target_id, "canonicalized_smiles_list", "missing_canonical_smiles", "A nonempty canonicalized_smiles_list is required for exact mass.", row_number)
                                continue
                            for smiles in smiles_list:
                                if not isinstance(smiles, str) or not smiles.strip():
                                    report(target_id, "canonicalized_smiles_list", "invalid_canonical_smiles", "Canonical SMILES entries must be nonempty strings.", row_number)
                                    continue
                                if smiles not in mass_cache:
                                    try:
                                        with rdBase.BlockLogs():
                                            mol = Chem.MolFromSmiles(smiles)
                                        if mol is None or mol.GetNumAtoms() == 0:
                                            raise ValueError("RDKit could not parse a nonempty molecule.")
                                        mass = float(rdMolDescriptors.CalcExactMolWt(mol))
                                        if not math.isfinite(mass) or mass <= 0:
                                            raise ValueError("RDKit exact mass must be finite and positive.")
                                        mass_cache[smiles] = (mass, None)
                                    except Exception as exc:
                                        mass_cache[smiles] = (None, f"{type(exc).__name__}: {exc}")
                                mass, error = mass_cache[smiles]
                                if error is not None:
                                    report(target_id, "canonicalized_smiles_list", "invalid_exact_mass_structure", f"SMILES {smiles!r}: {error}", row_number)
                                    continue
                                smiles_by_target[target_id].add(smiles)
                    progress.update(batch.num_rows)
                    offset = stop
            if visited != len(index):
                report(None, "file_position", "missing_structure_metadata_rows", "Not every audited row was found during the metadata scan.")

    all_smiles, all_masses, scalar_masses = [], [], []
    for target_id in variants["target_id"]:
        smiles = sorted(smiles_by_target[int(target_id)])
        masses = sorted({mass_cache[value][0] for value in smiles})
        if not masses:
            report(int(target_id), "exact_mass", "missing_variant_exact_mass", f"No valid exact mass remains for target variant {target_id}.")
        all_smiles.append(smiles)
        all_masses.append(masses)
        scalar_masses.append(masses[0] if len(masses) == 1 else np.nan)
    variants["canonicalized_smiles_list"] = pd.Series(all_smiles, index=variants.index, dtype=object)
    variants["exact_masses"] = pd.Series(all_masses, index=variants.index, dtype=object)
    variants["exact_mass"] = pd.Series(scalar_masses, index=variants.index, dtype="float64")
    index["precursor_mz"] = precursor_mz
    index["adduct"] = adducts
    if issues:
        part["issues"] = pd.concat([
            part["issues"], pd.DataFrame(issues, columns=_TRAINING_ISSUE_COLUMNS),
        ], ignore_index=True)


def _build_candidate_pool(train: dict, val: dict, mass_cache: dict) -> MassCandidatePool:
    """Keep all exact-mass variants, retaining a single row per key/label/mass."""
    records, fingerprints, seen = [], [], set()
    for split, part in (("train", train), ("val", val)):
        counts = part["variants"].groupby("canonicalized_inchikey14")["n_spectra"].sum()
        variant_counts = part["variants"]["canonicalized_inchikey14"].value_counts()
        for variant in part["variants"].sort_values(["canonicalized_inchikey14", "target_id"]).itertuples(index=False):
            packed = part["targets"][int(variant.target_id)]
            by_mass = {}
            for smiles in variant.canonicalized_smiles_list:
                by_mass.setdefault(mass_cache[smiles][0], []).append(smiles)
            for mass, smiles in sorted(by_mass.items()):
                identity = (variant.canonicalized_inchikey14, packed, mass)
                if identity in seen:
                    # Cross-split overlap is already a blocking preparation issue.
                    continue
                seen.add(identity)
                records.append({
                    "canonicalized_inchikey14": variant.canonicalized_inchikey14,
                    "canonicalized_smiles_list": sorted(smiles),
                    "exact_mass": mass, "split": split, "target_id": int(variant.target_id),
                    "n_spectra": int(variant.n_spectra),
                    "structure_spectra": int(counts[variant.canonicalized_inchikey14]),
                    "n_target_variants": int(variant_counts[variant.canonicalized_inchikey14]),
                })
                fingerprints.append(packed)
    columns = [
        "canonicalized_inchikey14", "canonicalized_smiles_list", "exact_mass", "split",
        "target_id", "n_spectra", "structure_spectra", "n_target_variants",
    ]
    frame = pd.DataFrame(records, columns=columns)
    packed = np.frombuffer(b"".join(fingerprints), dtype=np.uint8).reshape(-1, 256)
    return MassCandidatePool(frame, packed)


def _attach_observed_masses(path: Path, part: dict) -> None:
    """Record adduct-derived masses for the secondary validation diagnostic."""
    from .spectrum_mass import neutral_mass_from_adduct

    index, records = part["index"], []
    masses = np.full(len(index), np.nan, dtype=np.float64)
    columns = ["file_position", "row_index", "canonicalized_inchikey14", "precursor_mz", "adduct"]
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
    val_keys = sorted(set(val["variants"]["canonicalized_inchikey14"]))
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


def prepare_spectrum_training(
    train_path: str | Path,
    val_path: str | Path,
    config: dict,
    *,
    read_batch_size: int = 256,
    show_progress: bool = True,
) -> dict:
    """Audit spectra, fit training bit frequencies and build mass candidates.

    Parameters
    ----------
    train_path, val_path : str or pathlib.Path
        Training and validation Parquet files. One streaming spectrum audit
        is followed by a scan of structure and precursor metadata only.
        Peak arrays and unpacked labels remain bounded by read_batch_size.
        No model is run. canonicalized_smiles_list is required for masses.
    config : dict
        Version-3 feature configuration fitted on the training data. Both
        files use this same configuration; validation categories never
        change its vocabulary.
    read_batch_size : int, default 256
        Maximum spectra per Arrow read and input-validation batch.
    show_progress : bool, default True
        Show separate tqdm progress bars for the training and validation
        audits and mass metadata scans. Totals count original file rows;
        multiple issue records for one row do not advance progress twice.
        False disables progress bars without changing the preparation.

    Returns
    -------
    prepared : dict
        In-memory preparation with the following entries:

        * preparation_version: 3. Earlier weighted-BCE preparation
          dictionaries must be regenerated with this function.
        * config and feature_config_signature: a configuration copy and its
          identity, shared by readers, Fourier encoder and model.
        * train_path, val_path: resolved source-file paths as strings.
        * train_index, val_index: valid-row DataFrames containing
          file_position, row_index, canonicalized_inchikey14, target_id,
          precursor_mz and adduct. The latter two support observed-mass
          diagnostics; they are not substituted for structure exact masses.
          val_index additionally contains observed_neutral_mass. Unsupported
          adducts produce NaN and a nonblocking skip_observed_mass warning.
          target_id identifies the row's own label within its split. Their
          source_file attrs record path, byte size and modification time.
        * train_targets, val_targets: dictionaries mapping each split-local
          integer target_id to its np.packbits fingerprint (256 bytes).
          Distinct (structure key, fingerprint) pairs receive distinct IDs.
        * train_variants, val_variants: tables with target_id, structure key,
          n_spectra and structure_fraction (variant spectra / key spectra),
          canonicalized_smiles_list, exact_masses and exact_mass. exact_masses
          retains every distinct mass; exact_mass is NaN when masses differ.
        * df_target_variants: both variant tables with an additional split
          column. Multiple variants of one key are informational, not errors.
        * bit_frequencies: CPU float32 tensor of shape (2048,), estimated
          only from training labels. Each structure contributes total weight
          1; each of its label variants contributes its spectrum fraction.
          These frequencies initialize model output bias; BCE is unweighted.
        * df_bit_statistics: bit, positive_count, negative_count,
          positive_fraction for all 2048 training-label bits.
          Positive and negative counts are expected counts and may be
          fractional; each training structure contributes a total mass of 1.
        * df_issues: existing input-issue columns plus split ('train' or
          'val'). Ordinary bad rows are excluded. Overlapping split identities
          and empty splits have action='block_training'. Different valid
          fingerprints within one structure key do not create issue records.
          Invalid or missing structure metadata blocks candidate evaluation
          and training, rather than silently removing true structures.
        * candidate_pool: MassCandidatePool containing all train and val
          (structure key, fingerprint, exact mass) variants. Ranking must
          collapse matching variants to one score per key by taking max.
          Training negative sampling must request train_only=True.
        * df_candidates: descriptive copy of the candidate-variant table.
        * ranking_config: 10 ppm window, variant-aggregation policy,
          structure-derived query-mass source and RDKit version.
        * ranking_summary: candidate variant/key counts and validation
          counts for nontrivial, singleton and missing candidate queries.
          No nontrivial validation queries is a blocking preparation issue.
        * ready: False when any blocking issue remains. Training must reject
          such a preparation even if its remaining indices are nonempty.
        * summary: row, accepted-spectrum, accepted-structure, target-variant,
          multi-target-structure and skipped-row counts for each split.

    Raises
    ------
    TypeError, ValueError
        If arguments or configuration are invalid, or a file changes while
        it is scanned. Source-file and required-schema errors propagate.

    Notes
    -----
    Structure keys must be nonempty strings without surrounding whitespace.
    Spectra sharing a key may have different valid 2048-bit labels. Every
    spectrum retains its own label association. Sampling and split-isolation
    units remain the structure key, not the (key, fingerprint) pair.
    Training/validation key overlap blocks training even when the two splits
    contain different fingerprints. This function never repartitions data.

    RDKit CalcExactMolWt is applied once per unique supplied canonical SMILES.
    No adduct ions are added, charges changed or new standardization applied.
    Multiple labels and masses per key remain separate candidate variants,
    while the ranked identity remains canonicalized_inchikey14. True exact
    masses describe an oracle-mass offline ranking benchmark, not a test-time
    observable feature. They are never supplied as model input features.

    Packed labels occupy 256 bytes per (structure key, fingerprint) rather
    than storing an extra float32 label matrix for every spectrum. Memory
    also contains lightweight row indices and issue records. Arrays of all spectra or
    Fourier features are never materialized. This function creates no
    files, checkpoints or directories and does not start training.
    """
    _validate_spectrum_metadata_config(config)
    if isinstance(read_batch_size, bool) or not isinstance(read_batch_size, Integral) or read_batch_size < 1:
        raise ValueError("read_batch_size must be a positive integer.")
    if not isinstance(train_path, (str, Path)) or not isinstance(val_path, (str, Path)):
        raise TypeError("train_path and val_path must be Parquet paths.")
    if not isinstance(show_progress, bool):
        raise TypeError("show_progress must be a boolean.")

    feature_config = deepcopy(config)
    signature = _spectrum_config_signature(feature_config)
    train_path, val_path = Path(train_path).resolve(), Path(val_path).resolve()
    train = _audit_training_split(
        train_path, "train", feature_config, int(read_batch_size),
        show_progress=show_progress,
    )
    val = _audit_training_split(
        val_path, "val", feature_config, int(read_batch_size),
        show_progress=show_progress,
    )
    mass_cache = {}
    for path, split_name, part in ((train_path, "train", train), (val_path, "val", val)):
        _attach_structure_metadata(
            path, split_name, part, int(read_batch_size), mass_cache,
            show_progress=show_progress,
        )
    _attach_observed_masses(val_path, val)
    for path, split in ((train_path, train), (val_path, val)):
        if _file_identity(path) != split["index"].attrs["source_file"]:
            raise ValueError("A spectrum file changed during preparation; audit both splits again.")

    overlap = sorted(
        set(train["variants"]["canonicalized_inchikey14"])
        & set(val["variants"]["canonicalized_inchikey14"])
    )
    issue_frames = [part["issues"] for part in (train, val) if not part["issues"].empty]
    if overlap:
        issue_frames.append(pd.DataFrame([
            _training_data_issue(
                str(val_path), "val", "canonicalized_inchikey14", "structure_split_overlap",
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
            str(val_path), "val", "candidates", "no_nontrivial_validation_queries",
            "No validation structure has at least two mass-matched candidate keys; MRR model selection is undefined.",
            blocking=True,
        )
        issues = pd.concat([
            issues, pd.DataFrame([issue], columns=_TRAINING_ISSUE_COLUMNS),
        ], ignore_index=True)
    return {
        "preparation_version": 3,
        "config": feature_config,
        "feature_config_signature": signature,
        "train_path": str(train_path),
        "val_path": str(val_path),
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
