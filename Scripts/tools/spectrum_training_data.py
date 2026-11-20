"""In-memory spectrum audits and structure-balanced fingerprint weights."""

from copy import deepcopy
from itertools import islice
import math
from numbers import Integral, Real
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


def prepare_spectrum_training(
    train_path: str | Path,
    val_path: str | Path,
    config: dict,
    *,
    read_batch_size: int = 256,
    pos_weight_max: float = 10.0,
    show_progress: bool = True,
) -> dict:
    """Audit both splits and prepare structure-balanced BCE training in memory.

    Parameters
    ----------
    train_path, val_path : str or pathlib.Path
        Training and validation Parquet files. Each is scanned once using
        iter_spectra_batches with sampling='all'. Peak arrays and unpacked
        batch labels remain bounded by read_batch_size. No model is run.
    config : dict
        Version-3 feature configuration fitted on the training data. Both
        files use this same configuration; validation categories never
        change its vocabulary.
    read_batch_size : int, default 256
        Maximum spectra per Arrow read and input-validation batch.
    pos_weight_max : float, default 10
        Finite upper bound, at least 1, for positive-label weights. For each
        bit, let P be the expected positive count after choosing one spectrum
        uniformly within each of N unique training structures. Each label
        variant contributes its spectrum fraction within its structure.
        Use clip((N - P + 1) / (P + 1), 1, pos_weight_max). Smoothing
        avoids division by zero; the lower bound keeps all-positive bits
        trainable. Validation labels never contribute to these weights.
    show_progress : bool, default True
        Show separate tqdm progress bars for the training and validation
        audits. Totals count original file rows, including rejected spectra;
        multiple issue records for one row do not advance progress twice.
        False disables both progress bars without changing the preparation.

    Returns
    -------
    prepared : dict
        In-memory preparation with the following entries:

        * preparation_version: 2. Earlier one-label-per-key preparation
          dictionaries must be regenerated with this function.
        * config and feature_config_signature: a configuration copy and its
          identity, shared by readers, Fourier encoder and model.
        * train_path, val_path: resolved source-file paths as strings.
        * train_index, val_index: valid-row DataFrames containing
          file_position, row_index, canonicalized_inchikey14 and target_id.
          target_id identifies the row's own label within its split. Their
          source_file attrs record path, byte size and modification time.
        * train_targets, val_targets: dictionaries mapping each split-local
          integer target_id to its np.packbits fingerprint (256 bytes).
          Distinct (structure key, fingerprint) pairs receive distinct IDs.
        * train_variants, val_variants: tables with target_id, structure key,
          n_spectra and structure_fraction (variant spectra / key spectra).
        * df_target_variants: both variant tables with an additional split
          column. Multiple variants of one key are informational, not errors.
        * pos_weight: CPU float32 tensor of shape (2048,).
        * df_bit_statistics: bit, positive_count, negative_count,
          positive_fraction and pos_weight for all 2048 training-label bits.
          Positive and negative counts are expected counts and may be
          fractional; each training structure contributes a total mass of 1.
        * df_issues: existing input-issue columns plus split ('train' or
          'val'). Ordinary bad rows are excluded. Overlapping split identities
          and empty splits have action='block_training'. Different valid
          fingerprints within one structure key do not create issue records.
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

    Packed labels occupy 256 bytes per (structure key, fingerprint) rather
    than storing an extra float32 label matrix for every spectrum. Memory
    also contains lightweight row indices and issue records. Arrays of all spectra or
    Fourier features are never materialized. This function creates no
    files, checkpoints or directories and does not start training.
    """
    _validate_spectrum_metadata_config(config)
    if isinstance(read_batch_size, bool) or not isinstance(read_batch_size, Integral) or read_batch_size < 1:
        raise ValueError("read_batch_size must be a positive integer.")
    if (
        isinstance(pos_weight_max, bool) or not isinstance(pos_weight_max, Real)
        or not math.isfinite(pos_weight_max) or pos_weight_max < 1
    ):
        raise ValueError("pos_weight_max must be finite and at least 1.")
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
    weights = np.clip(
        (negative_count + 1.0) / (positive_count + 1.0), 1.0, float(pos_weight_max),
    ).astype(np.float32)
    fraction = positive_count / n_structures if n_structures else np.zeros(2048, dtype=np.float64)
    bit_statistics = pd.DataFrame({
        "bit": np.arange(2048, dtype=np.int64),
        "positive_count": positive_count,
        "negative_count": negative_count,
        "positive_fraction": fraction,
        "pos_weight": weights,
    })
    return {
        "preparation_version": 2,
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
        "pos_weight": torch.from_numpy(weights.copy()),
        "df_bit_statistics": bit_statistics,
        "df_issues": issues,
        "ready": not bool(issues["action"].eq("block_training").any()),
        "summary": {"train": train["summary"], "val": val["summary"]},
    }
