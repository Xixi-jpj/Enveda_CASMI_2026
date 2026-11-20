"""In-memory weighted-BCE training and structure-level spectrum validation."""

from copy import deepcopy
from math import ceil, cos, isfinite, pi
from numbers import Integral, Real
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from tqdm.auto import tqdm

from .cleaning import (
    _SPECTRUM_ISSUE_COLUMNS, _spectrum_config_signature,
    _validate_spectrum_metadata_config, iter_spectra_batches,
)
from .spectrum_fourier import SpectrumFourierEncoder


_ISSUE_COLUMNS = [*_SPECTRUM_ISSUE_COLUMNS, "split", "epoch"]


class SpectrumTrainingError(ValueError):
    """Stop an unsafe run while exposing collected records in df_issues."""

    def __init__(self, message: str, df_issues: pd.DataFrame):
        super().__init__(message)
        self.df_issues = df_issues.copy()


def _positive_int(name, value, *, zero=False):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < (0 if zero else 1):
        raise ValueError(f"{name} must be a {'nonnegative' if zero else 'positive'} integer.")


def _positive_real(name, value, *, zero=False):
    if (
        isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value)
        or (value < 0 if zero else value <= 0)
    ):
        raise ValueError(f"{name} must be a finite {'nonnegative' if zero else 'positive'} number.")


def _issues_frame(frames):
    nonempty = [frame for frame in frames if frame is not None and not frame.empty]
    if not nonempty:
        return pd.DataFrame(columns=_ISSUE_COLUMNS)
    return pd.concat(nonempty, ignore_index=True).reindex(columns=_ISSUE_COLUMNS)


def _fail(message, frames, split, epoch=None, *, key=None, position=None, field="training"):
    issue = {name: None for name in _ISSUE_COLUMNS}
    issue.update(
        split=split, epoch=epoch, canonicalized_inchikey14=key,
        file_position=position, field=field, issue_code="training_contract_error",
        severity="error", action="stop_training", message=message,
    )
    raise SpectrumTrainingError(message, _issues_frame([*frames, pd.DataFrame([issue])]))


def _check_prepared(model, prepared):
    """Check configuration, split identities and the fixed training weights."""
    if not isinstance(prepared, dict):
        raise TypeError("prepared must be returned by prepare_spectrum_training.")
    if prepared.get("preparation_version") != 2:
        raise ValueError("Preparation format changed; rerun prepare_spectrum_training to retain per-spectrum labels.")
    required = {
        "config", "feature_config_signature", "train_path", "val_path",
        "train_index", "val_index", "train_targets", "val_targets",
        "train_variants", "val_variants", "pos_weight", "ready", "df_issues",
    }
    missing = required - prepared.keys()
    if missing:
        raise KeyError(f"Missing preparation fields: {sorted(missing)}")
    if prepared["ready"] is not True:
        raise SpectrumTrainingError("Preparation has blocking issues; inspect prepared['df_issues'].", prepared["df_issues"])
    _validate_spectrum_metadata_config(prepared["config"])
    signature = _spectrum_config_signature(prepared["config"])
    if signature != prepared["feature_config_signature"]:
        raise ValueError("Prepared feature configuration changed; prepare the data again.")
    if not isinstance(model, nn.Module) or not hasattr(model, "feature_config"):
        raise TypeError("model must expose the SpectrumTransformer feature_config contract.")
    if _spectrum_config_signature(model.feature_config) != signature:
        raise ValueError("Model and prepared data use different feature configurations.")
    if next(model.parameters()).dtype != torch.float32:
        raise ValueError("These training helpers currently require float32 model parameters.")

    key_sets = []
    for split in ("train", "val"):
        index = prepared[f"{split}_index"]
        targets = prepared[f"{split}_targets"]
        variants = prepared[f"{split}_variants"]
        if not isinstance(index, pd.DataFrame) or index.empty:
            raise ValueError(f"{split}_index must be a nonempty prepared row index.")
        if not {"file_position", "canonicalized_inchikey14", "target_id"}.issubset(index.columns):
            raise ValueError(f"{split}_index is missing required columns.")
        if (
            not isinstance(variants, pd.DataFrame) or variants.empty
            or not {"target_id", "canonicalized_inchikey14", "n_spectra", "structure_fraction"}.issubset(variants.columns)
        ):
            raise ValueError(f"{split}_variants must describe each (structure, fingerprint) pair.")
        keys = set(index["canonicalized_inchikey14"])
        variant_ids = variants["target_id"].tolist()
        if (
            not isinstance(targets, dict) or set(variant_ids) != set(targets)
            or set(index["target_id"]) != set(targets)
            or keys != set(variants["canonicalized_inchikey14"])
            or variants["target_id"].duplicated().any()
            or any(isinstance(i, bool) or not isinstance(i, Integral) or i < 0 for i in variant_ids)
            or any(not isinstance(k, str) or not k or k != k.strip() for k in keys)
            or any(not isinstance(value, bytes) or len(value) != 256 for value in targets.values())
            or index["file_position"].duplicated().any()
        ):
            raise ValueError(f"{split} target variants and row index are inconsistent.")
        variant_lookup = variants.set_index("target_id")
        row_keys = index["target_id"].map(variant_lookup["canonicalized_inchikey14"])
        actual_counts = index.groupby("target_id").size().reindex(variant_ids).to_numpy()
        denominators = variants.groupby("canonicalized_inchikey14")["n_spectra"].transform("sum").to_numpy()
        if (
            not row_keys.eq(index["canonicalized_inchikey14"]).all()
            or not np.array_equal(actual_counts, variants["n_spectra"].to_numpy())
            or not np.allclose(variants["structure_fraction"].to_numpy(), actual_counts / denominators, rtol=1e-12, atol=1e-12)
        ):
            raise ValueError(f"{split} row-to-label associations or variant frequencies changed; prepare again.")
        path = Path(prepared[f"{split}_path"]).resolve()
        stat = path.stat()
        identity = index.attrs.get("source_file")
        expected = {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
        if identity != expected:
            raise ValueError(f"{split} source file changed or lost its identity; prepare it again.")
        key_sets.append(keys)
    if key_sets[0] & key_sets[1]:
        raise ValueError("Training and validation structures overlap; prepare disjoint splits.")

    weight = prepared["pos_weight"]
    if (
        not isinstance(weight, torch.Tensor) or weight.shape != (2048,)
        or not weight.is_floating_point() or not torch.isfinite(weight).all()
        or (weight <= 0).any()
    ):
        raise ValueError("pos_weight must contain 2048 finite positive values.")
    return weight.detach().to(device=next(model.parameters()).device, dtype=torch.float32).clone()


def _collect_batch_issues(batch, frames, split, epoch=None):
    frame = batch["df_issues"]
    if not frame.empty:
        frames.append(frame.assign(split=split, epoch=epoch))
        if frame["severity"].eq("error").any():
            raise SpectrumTrainingError(
                "A previously audited spectrum failed validation; prepare the data again.",
                _issues_frame(frames),
            )


def _check_batch_targets(batch, expected, row_lookup, frames, split, epoch=None):
    """Check each row's own audited label and return its target-variant ID."""
    labels = batch.get("targets")
    keys = batch.get("structure_keys", [])
    if not isinstance(labels, torch.Tensor) or labels.shape != (len(keys), 2048):
        _fail("Missing or misaligned fingerprint targets.", frames, split, epoch, field="fingerprint")
    values = labels.detach().cpu().numpy()
    if not np.isfinite(values).all() or not np.isin(values, [0, 1]).all():
        _fail("Targets must be finite binary fingerprints.", frames, split, epoch, field="fingerprint")
    positions = batch.get("file_positions", [])
    if len(positions) != len(keys):
        _fail("Missing or misaligned spectrum positions.", frames, split, epoch, field="file_position")
    selected = row_lookup.reindex(positions)
    if selected.isna().any().any():
        _fail("A spectrum position is absent from its audited index.", frames, split, epoch, field="file_position")
    packed = np.packbits(values.astype(np.uint8), axis=1)
    target_ids = []
    audited_rows = selected.itertuples(index=False, name=None)
    for i, (key, (audited_key, target_id)) in enumerate(zip(keys, audited_rows)):
        target_id = int(target_id)
        if key != audited_key or target_id not in expected or packed[i].tobytes() != expected[target_id]:
            _fail(
                "Spectrum fingerprint does not match the label audited for this file position.",
                frames, split, epoch, key=key, position=positions[i], field="fingerprint",
            )
        target_ids.append(target_id)
    return target_ids


def _check_logits(logits, size, frames, split, epoch=None):
    if (
        not isinstance(logits, torch.Tensor) or logits.shape != (size, 2048)
        or not logits.is_floating_point() or not torch.isfinite(logits).all()
    ):
        _fail("Model logits must be finite with shape (B, 2048).", frames, split, epoch, field="logits")


def train_spectrum_epoch(
    model, prepared: dict, optimizer, *, epoch: int,
    batch_size: int = 32, read_batch_size: int = 256,
    shuffle_buffer_size: int = 1024, seed: int = 42,
    max_grad_norm: float = 1.0, scheduler=None, show_progress: bool = True,
) -> dict:
    """Train one epoch with one sampled spectrum per training structure.

    Parameters
    ----------
    model : SpectrumTransformer
        Float32 model already placed on the intended device. This function
        selects training mode but does not move or reinitialize parameters.
    prepared : dict
        Ready result of prepare_spectrum_training. Supplies immutable source
        identities, per-row label associations, configuration and training
        weights. Different fingerprints within one structure are allowed;
        the sampled spectrum always supplies its own original binary label.
    optimizer : torch.optim.Optimizer
        Optimizer owning exactly the model's trainable parameters. Build it
        after placing the model on its device. Its state persists across calls.
    epoch : int
        Zero-based epoch number. Changing it redraws one spectrum per
        structure with the fixed seed and bounded shuffle of the reader.
    batch_size, read_batch_size, shuffle_buffer_size : int
        Model batch, Arrow read batch and selected-spectrum shuffle limits.
    seed : int, default 42
        Seed for spectrum selection. Does not reset model or dropout RNGs.
    max_grad_norm : float, default 1.0
        Gradient clipping limit. Nonfinite gradients stop before updating.
    scheduler : optional
        Scheduler stepped once after each optimizer update. It must refer
        to the supplied optimizer. No gradient accumulation is performed.
    show_progress : bool, default True
        Display completed structures, running weighted BCE and learning rate
        with tqdm. Each sampled spectrum represents one training structure.

    Returns
    -------
    result : dict
        epoch, n_spectra, n_structures, n_steps, weighted_bce, learning_rate
        and df_issues. Loss is averaged over actually processed spectra and
        all 2048 bits; the last partial batch has its actual sample weight.

    Notes
    -----
    Calling this function starts real training. It runs float32 weighted
    BCE only: no ranking loss, augmentation, automatic mixed precision or
    file writes. Fourier features are generated per batch without gradients.
    Unexpected label/input errors raise SpectrumTrainingError with df_issues.
    Earlier optimizer updates are not rolled back if a later batch fails.
    """
    for name, value in (("epoch", epoch), ("seed", seed)):
        _positive_int(name, value, zero=True)
    for name, value in (("batch_size", batch_size), ("read_batch_size", read_batch_size), ("shuffle_buffer_size", shuffle_buffer_size)):
        _positive_int(name, value)
    _positive_real("max_grad_norm", max_grad_norm)
    if not isinstance(show_progress, bool):
        raise TypeError("show_progress must be a boolean.")
    if not torch.is_grad_enabled() or torch.is_inference_mode_enabled():
        raise ValueError("Training cannot run inside no_grad or inference_mode.")
    weight = _check_prepared(model, prepared)
    if not isinstance(optimizer, torch.optim.Optimizer):
        raise TypeError("optimizer must be a torch optimizer.")
    parameters = [p for p in model.parameters() if p.requires_grad]
    owned = [p for group in optimizer.param_groups for p in group["params"]]
    if len(owned) != len(parameters) or {id(p) for p in owned} != {id(p) for p in parameters}:
        raise ValueError("Optimizer must own exactly the trainable model parameters.")
    if scheduler is not None and getattr(scheduler, "optimizer", None) is not optimizer:
        raise ValueError("scheduler must use the supplied optimizer.")
    model.train()
    fourier = SpectrumFourierEncoder(prepared["config"]).to(next(model.parameters()).device)
    row_lookup = prepared["train_index"].set_index("file_position")[["canonicalized_inchikey14", "target_id"]]
    expected_keys = set(prepared["train_variants"]["canonicalized_inchikey14"])
    batches = iter_spectra_batches(
        prepared["train_path"], prepared["config"],
        df_index=prepared["train_index"], sampling="structure", include_targets=True,
        batch_size=batch_size, read_batch_size=read_batch_size,
        shuffle_buffer_size=shuffle_buffer_size, seed=seed, epoch=epoch,
    )
    frames, seen = [], set()
    loss_sum, count, steps = 0.0, 0, 0
    progress = tqdm(
        total=len(expected_keys), desc=f"Train epoch {epoch + 1}",
        unit="structure", disable=not show_progress, leave=False,
        dynamic_ncols=True, mininterval=0.5,
    )
    try:
        for batch in batches:
            _collect_batch_issues(batch, frames, "train", epoch)
            size = batch["peaks"].shape[0]
            if not size:
                continue
            _check_batch_targets(batch, prepared["train_targets"], row_lookup, frames, "train", epoch)
            keys = batch["structure_keys"]
            if len(set(keys)) != size or seen.intersection(keys):
                _fail("A structure was sampled more than once in this epoch.", frames, "train", epoch)
            seen.update(keys)
            optimizer.zero_grad(set_to_none=True)
            # no_grad, rather than inference_mode: features feed trainable layers.
            with torch.no_grad():
                encoded = fourier(batch)
            logits = model(encoded)
            _check_logits(logits, size, frames, "train", epoch)
            targets = encoded["targets"].to(device=logits.device, dtype=torch.float32)
            loss = F.binary_cross_entropy_with_logits(logits.float(), targets, pos_weight=weight)
            if not torch.isfinite(loss):
                _fail("Weighted BCE became nonfinite.", frames, "train", epoch, field="loss")
            loss.backward()
            try:
                nn.utils.clip_grad_norm_(parameters, max_grad_norm, error_if_nonfinite=True)
            except RuntimeError as exc:
                _fail(f"Gradient clipping failed before the update: {exc}", frames, "train", epoch, field="gradient")
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            loss_sum += float(loss.detach()) * size
            count += size
            steps += 1
            progress.set_postfix(
                weighted_BCE=f"{loss_sum / count:.6f}",
                lr=f"{optimizer.param_groups[0]['lr']:.2e}", refresh=False,
            )
            progress.update(size)
    finally:
        try:
            batches.close()
        finally:
            progress.close()
    if seen != expected_keys:
        _fail("The epoch did not cover every prepared training structure.", frames, "train", epoch)
    _check_prepared(model, prepared)
    return {
        "epoch": int(epoch), "n_spectra": count, "n_structures": len(seen),
        "n_steps": steps, "weighted_bce": loss_sum / count,
        "learning_rate": float(optimizer.param_groups[0]["lr"]),
        "df_issues": _issues_frame(frames),
    }


def validate_spectrum_model(
    model, prepared: dict, *, batch_size: int = 32,
    read_batch_size: int = 256, threshold: float = 0.5,
    return_predictions: bool = False, show_progress: bool = True,
) -> dict:
    """Evaluate target variants first, then aggregate equally across structures.

    Parameters
    ----------
    model : SpectrumTransformer
        Float32 model. Evaluation and inference modes are used temporarily;
        the previous training/evaluation mode is restored even on failure.
    prepared : dict
        Ready preparation result. Only its training-derived pos_weight is
        used; validation labels never fit weights or feature encodings.
    batch_size, read_batch_size : int, default 32, 256
        Model and Arrow read batch sizes. Every prepared validation row is
        visited, without structure sampling or augmentation.
    threshold : float, default 0.5
        Sigmoid-score threshold for diagnostic fingerprint Tanimoto. Empty
        prediction and target sets have similarity 1. This threshold is not
        used by BCE or model selection, and weighted BCE is not calibration.
    return_predictions : bool, default False
        Add logits (the mean-logit array) and fingerprint (the true binary
        label, not a thresholded prediction) per target variant to
        df_variants. No single label or mean logit vector is fabricated for
        a structure containing different fingerprints.
    show_progress : bool, default True
        Display spectrum evaluation and fingerprint-variant aggregation with
        tqdm. The running spectrum_BCE is weighted per-spectrum loss, not
        the final structure-level validation loss.

    Returns
    -------
    result : dict
        metrics contains n_spectra, n_structures, n_target_variants, spectrum_weighted_bce,
        structure_weighted_bce, structure_bce and structure_tanimoto.
        df_variants contains one row per (structure, fingerprint), including
        target_id, n_spectra, structure_fraction and its three metrics.
        df_structures contains one row per structure with n_spectra,
        n_target_variants and weighted_bce, bce, tanimoto. df_issues holds
        input warnings. Average logits only within a target variant, compute
        its mean-bit losses, and weight variants within each structure by
        their spectrum fractions. Finally give structures equal weight.
        A single-label structure reduces to the former logit-mean metric.

    Notes
    -----
    Retains float64 running logit sums per target variant, not every spectrum's
    logits. Model parameters and existing gradients are not changed. Nothing
    is saved. Changed row labels or missing rows stop with df_issues rather
    than silently scoring an incomplete validation set. Aggregated-logit BCE
    is distinct from the mean of individual spectrum losses.
    """
    for name, value in (("batch_size", batch_size), ("read_batch_size", read_batch_size)):
        _positive_int(name, value)
    if isinstance(threshold, bool) or not isinstance(threshold, Real) or not 0 < threshold < 1:
        raise ValueError("threshold must be a finite number strictly between 0 and 1.")
    if not isinstance(return_predictions, bool):
        raise TypeError("return_predictions must be a boolean.")
    if not isinstance(show_progress, bool):
        raise TypeError("show_progress must be a boolean.")
    weight = _check_prepared(model, prepared)
    fourier = SpectrumFourierEncoder(prepared["config"]).to(next(model.parameters()).device)
    row_lookup = prepared["val_index"].set_index("file_position")[["canonicalized_inchikey14", "target_id"]]
    variant_lookup = prepared["val_variants"].set_index("target_id")
    frames, sums, counts, seen_positions = [], {}, {}, set()
    spectrum_loss, count = 0.0, 0
    was_training = model.training
    model.eval()
    batches = iter_spectra_batches(
        prepared["val_path"], prepared["config"], df_index=prepared["val_index"],
        sampling="all", include_targets=True,
        batch_size=batch_size, read_batch_size=read_batch_size,
    )
    records = []
    progress = None
    try:
        progress = tqdm(
            total=len(prepared["val_index"]), desc="Validate spectra",
            unit="spectrum", disable=not show_progress, leave=False,
            dynamic_ncols=True, mininterval=0.5,
        )
        with torch.inference_mode():
            for batch in batches:
                _collect_batch_issues(batch, frames, "val")
                size = batch["peaks"].shape[0]
                if not size:
                    continue
                target_ids = _check_batch_targets(batch, prepared["val_targets"], row_lookup, frames, "val")
                positions = batch["file_positions"]
                if len(set(positions)) != size or seen_positions.intersection(positions):
                    _fail("A validation spectrum was read more than once.", frames, "val")
                seen_positions.update(positions)
                encoded = fourier(batch)
                logits = model(encoded)
                _check_logits(logits, size, frames, "val")
                targets = encoded["targets"].to(device=logits.device, dtype=torch.float32)
                loss = F.binary_cross_entropy_with_logits(logits.float(), targets, pos_weight=weight)
                if not torch.isfinite(loss):
                    _fail("Validation BCE became nonfinite.", frames, "val", field="loss")
                spectrum_loss += float(loss) * size
                count += size
                values = logits.detach().cpu().to(torch.float64).numpy()
                for target_id, value in zip(target_ids, values):
                    if target_id in sums:
                        sums[target_id] += value
                        counts[target_id] += 1
                    else:
                        sums[target_id] = value.copy()
                        counts[target_id] = 1
                progress.set_postfix(
                    spectrum_BCE=f"{spectrum_loss / count:.6f}", refresh=False,
                )
                progress.update(size)
            if seen_positions != set(prepared["val_index"]["file_position"]) or set(sums) != set(prepared["val_targets"]):
                _fail("Validation did not cover every prepared spectrum and target variant.", frames, "val")
            if any(counts[i] != int(variant_lookup.loc[i, "n_spectra"]) for i in counts):
                _fail("Validation target-variant counts differ from preparation.", frames, "val")

            keys = sorted(sums)
            cpu_weight = weight.cpu()
            progress.close()
            progress = tqdm(
                total=len(keys), desc="Validate fingerprints", unit="variant",
                disable=not show_progress, leave=False,
                dynamic_ncols=True, mininterval=0.5,
            )
            for start in range(0, len(keys), 256):
                chunk = keys[start:start + 256]
                mean_logits = torch.from_numpy(np.stack([sums[k] / counts[k] for k in chunk])).float()
                target_array = np.stack([
                    np.unpackbits(np.frombuffer(prepared["val_targets"][k], dtype=np.uint8))
                    for k in chunk
                ])
                labels = torch.from_numpy(target_array).float()
                weighted = F.binary_cross_entropy_with_logits(mean_logits, labels, pos_weight=cpu_weight, reduction="none").mean(dim=1)
                plain = F.binary_cross_entropy_with_logits(mean_logits, labels, reduction="none").mean(dim=1)
                if not torch.isfinite(weighted).all() or not torch.isfinite(plain).all():
                    _fail("Structure-level validation loss became nonfinite.", frames, "val", field="loss")
                predicted = mean_logits.sigmoid() >= threshold
                actual = labels.bool()
                intersection = (predicted & actual).sum(dim=1)
                union = (predicted | actual).sum(dim=1)
                similarities = torch.where(union > 0, intersection / union.clamp_min(1), 1.0)
                for i, target_id in enumerate(chunk):
                    variant = variant_lookup.loc[target_id]
                    record = {
                        "target_id": target_id,
                        "canonicalized_inchikey14": variant["canonicalized_inchikey14"],
                        "n_spectra": counts[target_id],
                        "structure_fraction": float(variant["structure_fraction"]),
                        "weighted_bce": float(weighted[i]), "bce": float(plain[i]),
                        "tanimoto": float(similarities[i]),
                    }
                    if return_predictions:
                        record.update(logits=mean_logits[i].numpy().copy(), fingerprint=target_array[i].copy())
                    records.append(record)
                progress.update(len(chunk))
    finally:
        try:
            batches.close()
        finally:
            try:
                if progress is not None:
                    progress.close()
            finally:
                model.train(was_training)
    _check_prepared(model, prepared)
    variant_frame = pd.DataFrame(records)
    group = variant_frame.groupby("canonicalized_inchikey14", sort=True)
    frame = group.agg(n_spectra=("n_spectra", "sum"), n_target_variants=("target_id", "size"))
    for metric in ("weighted_bce", "bce", "tanimoto"):
        contributions = variant_frame[metric] * variant_frame["structure_fraction"]
        frame[metric] = contributions.groupby(variant_frame["canonicalized_inchikey14"], sort=True).sum()
    frame = frame.reset_index()
    return {
        "metrics": {
            "n_spectra": count, "n_structures": len(frame),
            "n_target_variants": len(variant_frame),
            "spectrum_weighted_bce": spectrum_loss / count,
            "structure_weighted_bce": float(frame["weighted_bce"].mean()),
            "structure_bce": float(frame["bce"].mean()),
            "structure_tanimoto": float(frame["tanimoto"].mean()),
        },
        "df_structures": frame, "df_variants": variant_frame, "df_issues": _issues_frame(frames),
    }


def _learning_rate_factor(completed_updates, total_steps, warmup_steps):
    """Describe the next update's warmup/cosine multiplier without side effects."""
    if warmup_steps and completed_updates < warmup_steps:
        return (completed_updates + 1) / warmup_steps
    progress = (completed_updates - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * (1 + cos(pi * min(1.0, max(0.0, progress))))


def fit_spectrum_transformer(
    model, prepared: dict, *, epochs: int, batch_size: int = 32,
    read_batch_size: int = 256, shuffle_buffer_size: int = 1024,
    learning_rate: float = 3e-4, weight_decay: float = 0.01,
    warmup_steps: int = 2000, max_grad_norm: float = 1.0,
    seed: int = 42, device=None, verbose: bool = True,
    show_progress: bool = True,
) -> dict:
    """Run weighted-BCE epochs and restore the best structure-validation model.

    Parameters
    ----------
    model : SpectrumTransformer
        Existing float32 model. Weights are not reinitialized. The model is
        modified by training and restored to its best validation state at
        completion. Returns in evaluation mode.
    prepared : dict
        Ready result of prepare_spectrum_training. Reused for all epochs.
    epochs : int
        Number of complete structure-sampled epochs. Each epoch uses its
        zero-based number to select a fresh spectrum for each structure.
    batch_size, read_batch_size, shuffle_buffer_size : int
        Model batch, Arrow batch and reader shuffle limits.
    learning_rate : float, default 3e-4
        Peak learning rate for AdamW with betas=(0.9, 0.98).
    weight_decay : float, default 0.01
        Applied to matrix weights, not one-dimensional bias/LayerNorm weights.
    warmup_steps : int, default 2000
        Optimizer updates for linear warmup, followed by cosine decay. Capped
        at total_steps - 1 for short runs; the effective value is returned.
    max_grad_norm : float, default 1.0
        Global gradient clipping limit.
    seed : int, default 42
        Seed for subsequent Torch randomness and structure sampling. For
        reproducible initialization, also set torch.manual_seed BEFORE
        constructing model; this function does not reset its existing weights.
    device : str, torch.device or None, default None
        Optional model device. Placement occurs before constructing AdamW.
        None keeps the model's device. No automatic GPU selection is made.
    verbose : bool, default True
        Print a compact training/validation line after each epoch.
    show_progress : bool, default True
        Display progress within each epoch: completed training structures,
        running weighted BCE and learning rate, followed by validation
        progress. No overall epoch-count bar is displayed. Independent of
        verbose; set both to False to suppress bars and epoch summaries.

    Returns
    -------
    result : dict
        model (same object, restored to best weights), best_state_dict (CPU
        tensor copies), best_epoch (one-based), best_metrics, df_history,
        df_issues, feature_config and training_config. Nothing is written to
        disk. The selection metric is lowest structure_weighted_bce.

    Notes
    -----
    Calling this function starts training. Each call creates a fresh
    optimizer and schedule; this is not an exact checkpoint-resume API.
    No optimizer state is returned alongside the restored best model, since
    the final optimizer would correspond to a different parameter state.
    This implementation uses float32, one update per batch, no ranking loss,
    no augmentation and no automatic saving of models, logs or audit files.
    """
    for name, value in (("epochs", epochs), ("batch_size", batch_size), ("read_batch_size", read_batch_size), ("shuffle_buffer_size", shuffle_buffer_size)):
        _positive_int(name, value)
    for name, value in (("warmup_steps", warmup_steps), ("seed", seed)):
        _positive_int(name, value, zero=True)
    _positive_real("learning_rate", learning_rate)
    _positive_real("weight_decay", weight_decay, zero=True)
    _positive_real("max_grad_norm", max_grad_norm)
    if not isinstance(verbose, bool):
        raise TypeError("verbose must be a boolean.")
    if not isinstance(show_progress, bool):
        raise TypeError("show_progress must be a boolean.")
    if not torch.is_grad_enabled() or torch.is_inference_mode_enabled():
        raise ValueError("Training cannot run inside no_grad or inference_mode.")
    _check_prepared(model, prepared)
    if device is not None:
        model.to(device=device)
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    parameters = [p for p in model.parameters() if p.requires_grad]
    if not parameters:
        raise ValueError("Model has no trainable parameters.")
    optimizer = torch.optim.AdamW([
        {"params": [p for p in parameters if p.ndim > 1], "weight_decay": weight_decay},
        {"params": [p for p in parameters if p.ndim <= 1], "weight_decay": 0.0},
    ], lr=learning_rate, betas=(0.9, 0.98))
    n_train_structures = prepared["train_variants"]["canonicalized_inchikey14"].nunique()
    total_steps = int(epochs) * ceil(n_train_structures / int(batch_size))
    effective_warmup = min(int(warmup_steps), total_steps - 1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: _learning_rate_factor(step, total_steps, effective_warmup),
    )
    history, frames = [], [prepared["df_issues"]]
    best_state, best_metrics, best_epoch = None, None, None
    best_score, updates = float("inf"), 0
    for epoch in range(int(epochs)):
        try:
            train = train_spectrum_epoch(
                model, prepared, optimizer, epoch=epoch, batch_size=batch_size,
                read_batch_size=read_batch_size, shuffle_buffer_size=shuffle_buffer_size,
                seed=seed, max_grad_norm=max_grad_norm, scheduler=scheduler,
                show_progress=show_progress,
            )
            frames.append(train["df_issues"])
            validation = validate_spectrum_model(
                model, prepared, batch_size=batch_size, read_batch_size=read_batch_size,
                show_progress=show_progress,
            )
        except SpectrumTrainingError as exc:
            raise SpectrumTrainingError(str(exc), _issues_frame([*frames, exc.df_issues])) from exc
        frames.append(validation["df_issues"].assign(epoch=epoch))
        metrics = validation["metrics"]
        updates += train["n_steps"]
        history.append({
            "epoch": epoch + 1, "optimizer_steps": updates,
            "train_weighted_bce": train["weighted_bce"],
            "val_structure_weighted_bce": metrics["structure_weighted_bce"],
            "val_structure_bce": metrics["structure_bce"],
            "val_structure_tanimoto": metrics["structure_tanimoto"],
            "train_spectra": train["n_spectra"], "val_spectra": metrics["n_spectra"],
            "val_structures": metrics["n_structures"], "learning_rate": train["learning_rate"],
        })
        if metrics["structure_weighted_bce"] < best_score:
            best_score = metrics["structure_weighted_bce"]
            best_epoch, best_metrics = epoch + 1, metrics.copy()
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        if verbose:
            tqdm.write(
                f"Epoch {epoch + 1}/{epochs} | train BCE {train['weighted_bce']:.6f} | "
                f"val structure BCE {metrics['structure_weighted_bce']:.6f} | "
                f"Tanimoto {metrics['structure_tanimoto']:.4f}",
            )
    model.load_state_dict(best_state)
    model.zero_grad(set_to_none=True)
    model.eval()
    return {
        "model": model, "best_state_dict": best_state, "best_epoch": best_epoch,
        "best_metrics": best_metrics, "df_history": pd.DataFrame(history),
        "df_issues": _issues_frame(frames), "feature_config": deepcopy(prepared["config"]),
        "training_config": {
            "epochs": int(epochs), "batch_size": int(batch_size), "seed": int(seed),
            "learning_rate": float(learning_rate), "weight_decay": float(weight_decay),
            "requested_warmup_steps": int(warmup_steps), "warmup_steps": effective_warmup,
            "total_steps": total_steps, "max_grad_norm": float(max_grad_norm),
            "selection_metric": "structure_weighted_bce", "precision": "float32",
            "validation_aggregation": "variant_logits_mean_then_spectrum_fraction_then_structure_mean",
        },
    }
