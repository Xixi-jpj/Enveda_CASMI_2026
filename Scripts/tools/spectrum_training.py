"""Plain-BCE/ranking training and mass-filtered structure retrieval metrics."""

from copy import deepcopy
from math import ceil, cos, isfinite, pi
from numbers import Integral, Real

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from tqdm.auto import tqdm

from .spectrum_inputs import (
    _SPECTRUM_ISSUE_COLUMNS, _spectrum_config_signature, _dataframe_source_identity,
    _validate_spectrum_metadata_config, iter_dataframe_batches,
)
from .spectrum_fourier import SpectrumFourierEncoder
from .spectrum_candidates import MassCandidatePool
from .spectrum_checkpoints import (
    atomic_csv_save, atomic_json_save, atomic_torch_save,
    cpu_state_dict, create_run_directory,
)
from .spectrum_ranking import (
    rank_mass_candidates, ranking_cross_entropy, ranking_loss_weight,
    sample_mass_negatives, soft_tanimoto,
)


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
        split=split, epoch=epoch, canonicalize_inchikey14=key,
        file_position=position, field=field, issue_code="training_contract_error",
        severity="error", action="stop_training", message=message,
    )
    raise SpectrumTrainingError(message, _issues_frame([*frames, pd.DataFrame([issue])]))


def _check_prepared(model, prepared):
    """Check split identities, per-spectrum labels and the retrieval contract."""
    if not isinstance(prepared, dict):
        raise TypeError("prepared must be returned by prepare_spectrum_training.")
    if prepared.get("preparation_version") != 5:
        raise ValueError("Training requires preparation version 5; rerun prepare_spectrum_training.")
    if prepared.get("source_type") != "dataframe":
        raise ValueError("Preparation requires source_type='dataframe'.")
    required = {
        "config", "feature_config_signature", "train_source", "val_source",
        "train_index", "val_index", "train_targets", "val_targets",
        "train_variants", "val_variants", "bit_frequencies", "ready", "df_issues",
        "candidate_pool", "ranking_config",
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
        if not {"file_position", "canonicalize_inchikey14", "target_id"}.issubset(index.columns):
            raise ValueError(f"{split}_index is missing required columns.")
        if (
            not isinstance(variants, pd.DataFrame) or variants.empty
            or not {"target_id", "canonicalize_inchikey14", "n_spectra", "structure_fraction", "exact_masses"}.issubset(variants.columns)
        ):
            raise ValueError(f"{split}_variants must describe each (structure, fingerprint) pair.")
        keys = set(index["canonicalize_inchikey14"])
        variant_ids = variants["target_id"].tolist()
        if (
            not isinstance(targets, dict) or set(variant_ids) != set(targets)
            or set(index["target_id"]) != set(targets)
            or keys != set(variants["canonicalize_inchikey14"])
            or variants["target_id"].duplicated().any()
            or any(isinstance(i, bool) or not isinstance(i, Integral) or i < 0 for i in variant_ids)
            or any(not isinstance(k, str) or not k or k != k.strip() for k in keys)
            or any(not isinstance(value, bytes) or len(value) != 256 for value in targets.values())
            or index["file_position"].duplicated().any()
        ):
            raise ValueError(f"{split} target variants and row index are inconsistent.")
        variant_lookup = variants.set_index("target_id")
        row_keys = index["target_id"].map(variant_lookup["canonicalize_inchikey14"])
        actual_counts = index.groupby("target_id").size().reindex(variant_ids).to_numpy()
        denominators = variants.groupby("canonicalize_inchikey14")["n_spectra"].transform("sum").to_numpy()
        if (
            not row_keys.eq(index["canonicalize_inchikey14"]).all()
            or not np.array_equal(actual_counts, variants["n_spectra"].to_numpy())
            or not np.allclose(variants["structure_fraction"].to_numpy(), actual_counts / denominators, rtol=1e-12, atol=1e-12)
        ):
            raise ValueError(f"{split} row-to-label associations or variant frequencies changed; prepare again.")
        for masses in variants["exact_masses"]:
            values = np.asarray(masses, dtype=np.float64)
            if values.ndim != 1 or not values.size or not np.isfinite(values).all() or (values <= 0).any():
                raise ValueError(f"{split} target variants require finite positive exact masses.")
        source = prepared[f"{split}_source"]
        if not isinstance(source, pd.DataFrame):
            raise TypeError(f"{split}_source must be a prepared DataFrame.")
        identity = index.attrs.get("source_dataframe")
        if identity != _dataframe_source_identity(source):
            raise ValueError(f"{split} source DataFrame changed or lost its identity; prepare it again.")
        positions = index["file_position"].tolist()
        if any(
            isinstance(position, bool) or not isinstance(position, Integral)
            or position < 0 or position >= len(source) for position in positions
        ):
            raise ValueError(f"{split} audited positions are outside the source DataFrame.")
        key_sets.append(keys)
    if key_sets[0] & key_sets[1]:
        raise ValueError("Training and validation structures overlap; prepare disjoint splits.")

    frequencies = prepared["bit_frequencies"]
    if (
        not isinstance(frequencies, torch.Tensor) or frequencies.shape != (2048,)
        or not frequencies.is_floating_point() or not torch.isfinite(frequencies).all()
        or ((frequencies < 0) | (frequencies > 1)).any()
    ):
        raise ValueError("bit_frequencies must contain 2048 finite values in [0, 1].")
    pool = prepared["candidate_pool"]
    if not isinstance(pool, MassCandidatePool) or set(pool.keys) != key_sets[0] | key_sets[1]:
        raise ValueError("Candidate pool must cover exactly the audited training and validation keys.")
    if any(bool(flag) != (key in key_sets[0]) for key, flag in zip(pool.keys, pool.is_train)):
        raise ValueError("Candidate split flags changed; validation structures cannot be training negatives.")
    if "observed_neutral_mass" not in prepared["val_index"]:
        raise ValueError("Missing measured-mass audit; rerun prepare_spectrum_training.")
    _positive_real("mass_tolerance_ppm", prepared["ranking_config"]["mass_tolerance_ppm"])
    return frequencies.detach().cpu().float().clone()


def _prepared_spectrum_batches(
    prepared, split, *, sampling, batch_size, seed=42, epoch=0,
):
    """Read audited positions from the prepared in-memory spectrum table."""
    return iter_dataframe_batches(
        prepared[f"{split}_source"], prepared["config"],
        df_index=prepared[f"{split}_index"], sampling=sampling,
        include_targets=True, batch_size=batch_size, seed=seed, epoch=epoch,
    )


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
                "Spectrum fingerprint does not match the label audited for this row position.",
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
    batch_size: int = 32, seed: int = 42,
    max_grad_norm: float = 1.0, scheduler=None, show_progress: bool = True,
    global_step: int = 0, n_negatives: int = 31,
    ranking_warmup_steps: int = 3000, ranking_ramp_steps: int = 2000,
) -> dict:
    """Train one epoch with one sampled spectrum per training structure.

    Parameters
    ----------
    model : SpectrumTransformer
        Float32 model already placed on the intended device. This function
        selects training mode but does not move or reinitialize parameters.
    prepared : dict
        Ready version-5 DataFrame preparation. Supplies source identities,
        per-row label associations, configuration and training
        bit frequencies. Different fingerprints within one structure are allowed;
        the sampled spectrum always supplies its own original binary label.
    optimizer : torch.optim.Optimizer
        Optimizer owning exactly the model's trainable parameters. Build it
        after placing the model on its device. Its state persists across calls.
    epoch : int
        Zero-based epoch number. Changing it redraws one spectrum per
        structure and globally shuffles all selected spectra with the seed.
    batch_size : int, default 32
        Maximum spectra per model batch. Selected positions are shuffled
        globally before batching, independent of this value.
    seed : int, default 42
        Seed for spectrum selection. Does not reset model or dropout RNGs.
    max_grad_norm : float, default 1.0
        Gradient clipping limit. Nonfinite gradients stop before updating.
    scheduler : optional
        Scheduler stepped once after each optimizer update. It must refer
        to the supplied optimizer. No gradient accumulation is performed.
    show_progress : bool, default True
        Display completed training structures, BCE, ranking loss and
        learning rate with tqdm. Each sampled spectrum represents one
        training structure.
    global_step : int, default 0
        Number of optimizer updates completed before this epoch. Carry the
        returned global_step into the next epoch; lambda never resets there.
    n_negatives : int, default 31
        Maximum distinct training structures sampled without replacement in
        the exact-mass window. Missing slots are masked; no negatives means
        zero ranking contribution for that spectrum.
    ranking_warmup_steps, ranking_ramp_steps : int, default 3000, 2000
        Lambda is zero for the first warmup updates, then increases linearly
        to one over ramp updates. Negative sampling starts when lambda > 0.

    Returns
    -------
    result : dict
        epoch, n_spectra, n_structures, n_steps, global_step, loss, bce,
        ranking_loss, ranking_weight, temperature, negative_coverage,
        n_ranking_spectra, n_spectra_with_negatives, learning_rate, df_issues.
        Losses are sample means including zero-ranking rows. Negative
        coverage is measured only on rows processed after lambda becomes
        positive; it is zero during the BCE-only warmup.

    Notes
    -----
    Calling this function starts real training. It runs float32 plain
    BCE plus scheduled ranking CE: no positive-bit weights, augmentation,
    automatic mixed precision or file writes. Fourier features are generated
    per batch without gradients. Ranking uses each row's own true label and
    training-only mass-matched negatives; validation labels never supply them.
    Select and globally shuffle audited DataFrame row positions,
    reading only each batch from the already resident table. Packed labels
    are unpacked per batch. No disk cache is created. DataFrame
    content identities are checked before execution, including shared arrays.
    Unexpected label/input errors raise SpectrumTrainingError with df_issues.
    Earlier optimizer updates are not rolled back if a later batch fails.
    """
    for name, value in (("epoch", epoch), ("seed", seed), ("global_step", global_step), ("ranking_warmup_steps", ranking_warmup_steps)):
        _positive_int(name, value, zero=True)
    _positive_int("batch_size", batch_size)
    _positive_real("max_grad_norm", max_grad_norm)
    _positive_int("n_negatives", n_negatives)
    _positive_int("ranking_ramp_steps", ranking_ramp_steps)
    if not isinstance(show_progress, bool):
        raise TypeError("show_progress must be a boolean.")
    if not torch.is_grad_enabled() or torch.is_inference_mode_enabled():
        raise ValueError("Training cannot run inside no_grad or inference_mode.")
    _check_prepared(model, prepared)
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
    row_lookup = prepared["train_index"].set_index("file_position")[["canonicalize_inchikey14", "target_id"]]
    variant_lookup = prepared["train_variants"].set_index("target_id")
    ppm = prepared["ranking_config"]["mass_tolerance_ppm"]
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(epoch), 1729]))
    expected_keys = set(prepared["train_variants"]["canonicalize_inchikey14"])
    batches = _prepared_spectrum_batches(
        prepared, "train", sampling="structure",
        batch_size=batch_size, seed=seed, epoch=epoch,
    )
    frames, seen = [], set()
    loss_sum, bce_sum, rank_sum, count, steps = 0.0, 0.0, 0.0, 0, 0
    ranking_spectra, spectra_with_negatives, coefficient = 0, 0, 0.0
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
            target_ids = _check_batch_targets(batch, prepared["train_targets"], row_lookup, frames, "train", epoch)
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
            bce = F.binary_cross_entropy_with_logits(logits.float(), targets)
            coefficient = ranking_loss_weight(
                int(global_step) + steps, warmup_steps=ranking_warmup_steps,
                ramp_steps=ranking_ramp_steps,
            )
            rank_loss = logits.new_zeros(())
            if coefficient > 0:
                negatives = sample_mass_negatives(
                    prepared["candidate_pool"], keys,
                    variant_lookup.loc[target_ids, "exact_masses"].tolist(),
                    batch["targets"].detach().cpu().numpy(), rng=rng,
                    n_negatives=n_negatives, ppm=ppm,
                )
                rank_loss = ranking_cross_entropy(
                    logits.float(), targets,
                    torch.as_tensor(negatives["fingerprints"], device=logits.device, dtype=torch.float32),
                    torch.as_tensor(negatives["mask"], device=logits.device),
                    model.ranking_temperature,
                )
                ranking_spectra += size
                spectra_with_negatives += int(negatives["mask"].any(axis=1).sum())
            loss = bce + coefficient * rank_loss
            if not torch.isfinite(loss):
                _fail("BCE plus ranking loss became nonfinite.", frames, "train", epoch, field="loss")
            loss.backward()
            try:
                nn.utils.clip_grad_norm_(parameters, max_grad_norm, error_if_nonfinite=True)
            except RuntimeError as exc:
                _fail(f"Gradient clipping failed before the update: {exc}", frames, "train", epoch, field="gradient")
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            loss_sum += float(loss.detach()) * size
            bce_sum += float(bce.detach()) * size
            rank_sum += float(rank_loss.detach()) * size
            count += size
            steps += 1
            progress.set_postfix(
                BCE=f"{bce_sum / count:.5f}", rank_CE=f"{rank_sum / count:.4f}",
                lam=f"{coefficient:.3f}", tau=f"{float(model.ranking_temperature.detach()):.3f}",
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
        "n_steps": steps, "global_step": int(global_step) + steps,
        "loss": loss_sum / count, "bce": bce_sum / count,
        "ranking_loss": rank_sum / count, "ranking_weight": coefficient,
        "temperature": float(model.ranking_temperature.detach()),
        "n_ranking_spectra": ranking_spectra,
        "n_spectra_with_negatives": spectra_with_negatives,
        "negative_coverage": spectra_with_negatives / ranking_spectra if ranking_spectra else 0.0,
        "learning_rate": float(optimizer.param_groups[0]["lr"]),
        "df_issues": _issues_frame(frames),
    }


def _rank_validation_structures(prepared, sums, counts, variant_lookup, *, show_progress):
    """Rank one mean-logit query per key with exact and observed mass windows."""
    pool = prepared["candidate_pool"]
    ppm = prepared["ranking_config"]["mass_tolerance_ppm"]
    observed_masses = prepared["val_index"].groupby("canonicalize_inchikey14")["observed_neutral_mass"].median()
    groups = variant_lookup.groupby("canonicalize_inchikey14", sort=True)
    records = []
    with tqdm(total=len(groups), desc="Validate ranking", unit="structure",
              disable=not show_progress, leave=False, dynamic_ncols=True,
              mininterval=0.5) as progress:
        for key, variants in groups:
            ids = variants.index.tolist()
            mean_logits = sum((sums[i] for i in ids), np.zeros(2048, dtype=np.float64)) / sum(counts[i] for i in ids)
            masses = np.unique(pool.masses[pool.key_to_indices[key]])
            ranked = rank_mass_candidates(pool, mean_logits, key, masses, ppm=ppm)
            observed_mass = float(observed_masses.loc[key])
            available = bool(np.isfinite(observed_mass) and observed_mass > 0)
            measured = dict(n_candidates=0, rank=float("nan"), reciprocal_rank_at_25=float("nan"), top1=float("nan"))
            truth_present = False
            if available:
                matching = pool.indices_within(observed_mass, ppm=ppm)
                keys = set(pool.keys[matching])
                truth_present = key in keys
                if truth_present:
                    measured = rank_mass_candidates(pool, mean_logits, key, observed_mass, ppm=ppm)
                else:
                    # Do not insert a missing true candidate or silently discard a failed query.
                    measured = dict(n_candidates=len(keys), rank=float("inf"), reciprocal_rank_at_25=0.0, top1=0.0)
            records.append({
                "canonicalize_inchikey14": key, "query_masses": masses.tolist(),
                **ranked, "ranking_eligible": ranked["n_candidates"] >= 2,
                "observed_neutral_mass": observed_mass,
                "observed_mass_available": available,
                "observed_true_present": truth_present,
                "observed_ranking_eligible": available and measured["n_candidates"] >= 2,
                **{f"observed_{name}": value for name, value in measured.items()},
            })
            progress.update(1)
    return pd.DataFrame(records)


def validate_spectrum_model(
    model, prepared: dict, *, batch_size: int = 32,
    return_predictions: bool = False,
    show_progress: bool = True,
) -> dict:
    """Evaluate mass-filtered structure ranking, plain BCE and soft Tanimoto.

    Parameters
    ----------
    model : SpectrumTransformer
        Float32 model. Evaluation/inference modes are temporary; the original
        model mode is restored even if reading, scoring or display fails.
    prepared : dict
        Version-5 DataFrame preparation. The candidate pool contains all
        audited train and validation structure variants; validation never
        changes training frequencies or supplies training negatives.
    batch_size : int, default 32
        Maximum spectra per model batch. Visit every valid validation spectrum.
    return_predictions : bool, default False
        Add mean logits and the true binary fingerprint to df_variants.
        fingerprint is a label, not a thresholded model prediction.
    show_progress : bool, default True
        Show spectrum inference, auxiliary fingerprint metrics and retrieval
        progress. Running spectrum_BCE is unweighted per-spectrum loss.

    Returns
    -------
    result : dict
        metrics, df_structures, df_variants and df_issues. The primary
        mrr_at_25 and top1 average only keys with at least two mass-matched
        candidate keys. n_ranking_queries and ranking_coverage report that
        denominator. An empty eligible set returns NaN, never a fictitious
        score; fit refuses to select a checkpoint from it.

        Each df_structures row includes candidate count, average-tie rank,
        reciprocal_rank_at_25, top1 and ranking_eligible, plus observed_*
        fields for a second measured-mass evaluation. Plain BCE and soft
        Tanimoto are first computed against each target variant's own label,
        weighted by its spectrum fraction, then averaged equally over keys.

    Notes
    -----
    Ranking averages logits over every spectrum of a validation key. For the
    primary query, take the union of 10-ppm windows around all exact masses
    of that true key. Score every matching variant by fingerprint dot logits
    and take the maximum per candidate key. Ties use their average occupied
    rank; ranks above 25 contribute zero. Top-1 requires average rank one.

    The auxiliary observed-mass query uses the median of valid per-spectrum
    masses inferred only from precursor_mz and adduct. Missing true keys
    contribute zero, without inserting the true candidate. Metrics include
    mass availability, true-key coverage and observed MRR over all available
    queries as well as the subset with at least two candidates. This report
    does not select models. No probability threshold or pos_weight is used.
    Nothing is saved and model parameters/gradients are not updated.
    """
    _positive_int("batch_size", batch_size)
    for name, value in (("return_predictions", return_predictions), ("show_progress", show_progress)):
        if not isinstance(value, bool):
            raise TypeError(f"{name} must be a boolean.")
    _check_prepared(model, prepared)
    fourier = SpectrumFourierEncoder(prepared["config"]).to(next(model.parameters()).device)
    row_lookup = prepared["val_index"].set_index("file_position")[["canonicalize_inchikey14", "target_id"]]
    variant_lookup = prepared["val_variants"].set_index("target_id")
    frames, sums, counts, seen_positions = [], {}, {}, set()
    spectrum_loss, count = 0.0, 0
    was_training = model.training
    model.eval()
    batches = _prepared_spectrum_batches(
        prepared, "val", sampling="all",
        batch_size=batch_size,
    )
    records, progress = [], None
    try:
        progress = tqdm(total=len(prepared["val_index"]), desc="Validate spectra",
                        unit="spectrum", disable=not show_progress, leave=False,
                        dynamic_ncols=True, mininterval=0.5)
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
                loss = F.binary_cross_entropy_with_logits(logits.float(), targets)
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
                progress.set_postfix(spectrum_BCE=f"{spectrum_loss / count:.6f}", refresh=False)
                progress.update(size)
            if seen_positions != set(prepared["val_index"]["file_position"]) or set(sums) != set(prepared["val_targets"]):
                _fail("Validation did not cover every prepared spectrum and target variant.", frames, "val")
            if any(counts[i] != int(variant_lookup.loc[i, "n_spectra"]) for i in counts):
                _fail("Validation target-variant counts differ from preparation.", frames, "val")
            keys = sorted(sums)
            progress.close()
            progress = tqdm(total=len(keys), desc="Validate fingerprints", unit="variant",
                            disable=not show_progress, leave=False,
                            dynamic_ncols=True, mininterval=0.5)
            for start in range(0, len(keys), 256):
                chunk = keys[start:start + 256]
                mean_logits = torch.from_numpy(np.stack([sums[k] / counts[k] for k in chunk])).float()
                target_array = np.stack([
                    np.unpackbits(np.frombuffer(prepared["val_targets"][k], dtype=np.uint8)) for k in chunk
                ])
                labels = torch.from_numpy(target_array).float()
                plain = F.binary_cross_entropy_with_logits(mean_logits, labels, reduction="none").mean(dim=1)
                similarities = soft_tanimoto(mean_logits.sigmoid(), labels)
                if not torch.isfinite(plain).all() or not torch.isfinite(similarities).all():
                    _fail("Auxiliary validation metrics became nonfinite.", frames, "val", field="loss")
                for i, target_id in enumerate(chunk):
                    variant = variant_lookup.loc[target_id]
                    record = {
                        "target_id": target_id,
                        "canonicalize_inchikey14": variant["canonicalize_inchikey14"],
                        "n_spectra": counts[target_id],
                        "structure_fraction": float(variant["structure_fraction"]),
                        "bce": float(plain[i]), "soft_tanimoto": float(similarities[i]),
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
    group = variant_frame.groupby("canonicalize_inchikey14", sort=True)
    frame = group.agg(n_spectra=("n_spectra", "sum"), n_target_variants=("target_id", "size"))
    for metric in ("bce", "soft_tanimoto"):
        contributions = variant_frame[metric] * variant_frame["structure_fraction"]
        frame[metric] = contributions.groupby(variant_frame["canonicalize_inchikey14"], sort=True).sum()
    frame = frame.reset_index().merge(
        _rank_validation_structures(prepared, sums, counts, variant_lookup, show_progress=show_progress),
        on="canonicalize_inchikey14", how="left", validate="one_to_one",
    )
    eligible = frame["ranking_eligible"]
    observed = frame["observed_mass_available"]
    observed_eligible = frame["observed_ranking_eligible"]
    return {
        "metrics": {
            "n_spectra": count, "n_structures": len(frame),
            "n_target_variants": len(variant_frame),
            "mrr_at_25": float(frame.loc[eligible, "reciprocal_rank_at_25"].mean()),
            "top1": float(frame.loc[eligible, "top1"].mean()),
            "n_ranking_queries": int(eligible.sum()),
            "n_singleton_queries": int(frame["n_candidates"].eq(1).sum()),
            "ranking_coverage": float(eligible.mean()),
            "spectrum_bce": spectrum_loss / count,
            "structure_bce": float(frame["bce"].mean()),
            "structure_soft_tanimoto": float(frame["soft_tanimoto"].mean()),
            "observed_mrr_at_25": float(frame.loc[observed_eligible, "observed_reciprocal_rank_at_25"].mean()),
            "observed_top1": float(frame.loc[observed_eligible, "observed_top1"].mean()),
            "observed_mrr_at_25_all": float(frame.loc[observed, "observed_reciprocal_rank_at_25"].mean()),
            "n_observed_mass_queries": int(observed.sum()),
            "n_observed_ranking_queries": int(observed_eligible.sum()),
            "n_observed_missing_mass_queries": int((~observed).sum()),
            "n_observed_missing_truth_queries": int((observed & ~frame["observed_true_present"]).sum()),
            "n_observed_empty_queries": int((observed & frame["observed_n_candidates"].eq(0)).sum()),
            "observed_truth_coverage": float(frame.loc[observed, "observed_true_present"].mean()),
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
    learning_rate: float = 3e-4, weight_decay: float = 0.01,
    warmup_steps: int = 2000, max_grad_norm: float = 1.0,
    seed: int = 42, device=None, verbose: bool = True,
    show_progress: bool = True,
    n_negatives: int = 31, ranking_warmup_steps: int = 3000,
    ranking_ramp_steps: int = 2000,
    early_stop: bool = True, patience: int = 10, min_delta: float = 0.0,
    save_dir=None, save_last: bool = True,
) -> dict:
    """Train with optional early stopping and atomic per-epoch checkpoints.

    Parameters
    ----------
    model : SpectrumTransformer
        Float32 SpectrumTransformer with a learnable ranking temperature.
        On first use, initialize output bias from training bit frequencies;
        the saved initialization flag prevents overwriting a trained bias.
        Other weights are not reinitialized. Return in evaluation mode with
        the best validation-MRR weights, including the learned temperature.
    prepared : dict
        Ready version-5 DataFrame preparation with exact-mass candidate
        variants.
    epochs : int
        Maximum number of complete structure-sampled epochs. Each epoch uses its
        zero-based number to select one spectrum uniformly per structure,
        then globally shuffle all selected spectra before model batching.
    batch_size : int, default 32
        Maximum spectra per model batch. Does not limit the global shuffling
        of selected row positions.
    learning_rate : float, default 3e-4
        Peak learning rate for AdamW with betas=(0.9, 0.98).
    weight_decay : float, default 0.01
        Applied to matrix weights, not bias/LayerNorm or scalar temperature.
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
        running BCE/ranking loss and learning rate,
        followed by validation. No overall epoch-count bar is displayed.
        Independent of verbose; set both to False to suppress bars and summaries.
    n_negatives : int, default 31
        Maximum distinct training-only mass-matched negative structures.
    ranking_warmup_steps, ranking_ramp_steps : int, default 3000, 2000
        Lambda is zero on updates 1..3000, then rises to one at update 5000.
        The counter continues across epochs. Learning-rate warmup is separate.
    early_stop : bool, default True
        Stop after patience validation epochs without a significant increase
        in the primary nontrivial-query MRR@25. False runs all requested epochs.
    patience : int, default 10
        Positive number of consecutive non-improving epochs allowed after the
        first validation. The epoch reaching this count is saved before stopping.
    min_delta : float, default 0
        Nonnegative absolute MRR improvement required to reset patience.
        Score must be strictly greater than the early-stop reference plus this
        value. Small improvements may accumulate above the last reference.
        Best-weight selection is separate: every strict new maximum is kept,
        even if its improvement is smaller than min_delta. Ties keep the earlier
        best. Learning-rate/ranking warmups do not suspend early stopping.
    save_dir : str, os.PathLike or None, default None
        Parent directory for a new unique run subdirectory. None disables all
        file writes. When provided, save feature_config.json, training_config.json,
        history.csv, issues.csv and run_summary.json, plus best.pt whenever MRR
        improves. Individual files use same-directory temporary files and atomic
        replacement. Save failures propagate; existing run directories are never
        reused. Only metadata and states are saved, not source DataFrames.
    save_last : bool, default True
        Also overwrite this run's last.pt after each completely validated epoch.
        It contains that epoch's model, optimizer, scheduler and Torch RNG states,
        before the in-memory model is restored to best. False saves only best.pt
        and reports. Has no effect when save_dir is None.

    Returns
    -------
    result : dict
        model (same object, restored to best weights), best_state_dict (CPU
        tensor copies), best_epoch (one-based), best_metrics, df_history,
        df_issues, feature_config and training_config. Also epochs_completed,
        stopped_early, stop_reason ('early_stopping' or 'max_epochs'), early_stopping
        state, run_dir (absolute string or None), and saved_files (absolute paths).
        Select the highest mrr_at_25 among queries with at least two
        candidate keys; ties keep the earlier epoch. Auxiliary BCE, soft
        Tanimoto and observed-mass retrieval do not select the checkpoint.

    Notes
    -----
    Calling this function starts training. Each call creates a fresh
    optimizer and schedule; this is not an exact checkpoint-resume API.
    Optimizer/scheduler states belong to last.pt, not to the restored best model.
    Saved files are checkpoint dictionaries, loadable with weights_only=True.
    There is no resume_from interface; calling fit again starts a new optimizer,
    epoch counter and schedules even when existing model weights are supplied.
    This implementation uses float32 and one update per batch, plain BCE
    without pos_weight plus scheduled ranking CE. Each call starts a new
    ranking-step counter, optimizer and learning-rate schedule. No augmentation
    or automatic mixed precision is performed. The cosine schedule uses the
    requested maximum epochs; an early stop does not retroactively compress it.
    Each epoch shuffles audited row positions and selects current batches
    from the resident source, without another full peak-array cache. Source content
    identities are rechecked before training/validation; no disk cache or
    changes to the source data are made. Interrupted/failed epochs do not replace
    the last complete checkpoint. Earlier optimizer updates are not rolled back
    if a later batch or file write fails.
    """
    for name, value in (("epochs", epochs), ("batch_size", batch_size)):
        _positive_int(name, value)
    for name, value in (("warmup_steps", warmup_steps), ("seed", seed)):
        _positive_int(name, value, zero=True)
    _positive_real("learning_rate", learning_rate)
    _positive_real("weight_decay", weight_decay, zero=True)
    _positive_real("max_grad_norm", max_grad_norm)
    _positive_int("n_negatives", n_negatives)
    _positive_int("ranking_warmup_steps", ranking_warmup_steps, zero=True)
    _positive_int("ranking_ramp_steps", ranking_ramp_steps)
    _positive_int("patience", patience)
    _positive_real("min_delta", min_delta, zero=True)
    for name, value in (("early_stop", early_stop), ("save_last", save_last)):
        if not isinstance(value, bool):
            raise TypeError(f"{name} must be a boolean.")
    if not isinstance(verbose, bool):
        raise TypeError("verbose must be a boolean.")
    if not isinstance(show_progress, bool):
        raise TypeError("show_progress must be a boolean.")
    if not torch.is_grad_enabled() or torch.is_inference_mode_enabled():
        raise ValueError("Training cannot run inside no_grad or inference_mode.")
    frequencies = _check_prepared(model, prepared)
    if not hasattr(model, "initialize_output_bias") or not hasattr(model, "log_temperature"):
        raise TypeError("Recreate SpectrumTransformer with the new ranking-temperature and bias-initialization parameters.")
    if not prepared.get("ranking_summary", {}).get("n_val_nontrivial_queries", 0):
        raise ValueError("MRR@25 model selection requires at least one validation query with two candidate keys.")
    run_dir = create_run_directory(save_dir) if save_dir is not None else None
    if device is not None:
        model.to(device=device)
    initialized_bias = not model.output_bias_initialized
    if initialized_bias:
        model.initialize_output_bias(frequencies)
    initial_temperature = float(model.ranking_temperature.detach())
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
    n_train_structures = prepared["train_variants"]["canonicalize_inchikey14"].nunique()
    total_steps = int(epochs) * ceil(n_train_structures / int(batch_size))
    effective_warmup = min(int(warmup_steps), total_steps - 1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: _learning_rate_factor(step, total_steps, effective_warmup),
    )
    training_config = {
        "epochs": int(epochs), "batch_size": int(batch_size), "seed": int(seed),
        "sampling": "one_spectrum_per_structure", "shuffle_mode": "global_selected_spectra",
        "learning_rate": float(learning_rate), "weight_decay": float(weight_decay),
        "requested_warmup_steps": int(warmup_steps), "warmup_steps": effective_warmup,
        "total_steps": total_steps, "max_grad_norm": float(max_grad_norm),
        "n_negatives": int(n_negatives), "ranking_warmup_steps": int(ranking_warmup_steps),
        "ranking_ramp_steps": int(ranking_ramp_steps),
        "initial_ranking_temperature": initial_temperature, "initialized_output_bias": initialized_bias,
        "selection_metric": "mrr_at_25", "selection_mode": "max", "precision": "float32",
        "bce_pos_weight": None, "mass_tolerance_ppm": prepared["ranking_config"]["mass_tolerance_ppm"],
        "validation_aggregation": "mean_logits_per_key_max_score_per_mass_matched_candidate_key",
        "primary_query_mass": "union_of_true_structure_exact_mass_windows",
        "secondary_query_mass": "median_precursor_adduct_neutral_mass",
        "early_stop": early_stop, "patience": int(patience), "min_delta": float(min_delta),
        "save_dir": str(run_dir.parent) if run_dir is not None else None,
        "save_last": save_last,
    }
    history, frames = [], [prepared["df_issues"]]
    best_state, best_metrics, best_epoch = None, None, None
    best_score, updates = -float("inf"), 0
    early_state = {
        "enabled": early_stop, "patience": int(patience), "min_delta": float(min_delta),
        "best_score": None, "bad_epochs": 0,
    }
    stopped_early, stop_reason = False, None
    saved_files = {}

    def save_reports(status, *, error=None):
        if run_dir is None:
            return
        if history:
            atomic_csv_save(pd.DataFrame(history), run_dir / "history.csv")
            saved_files["history"] = str(run_dir / "history.csv")
        atomic_csv_save(_issues_frame(frames), run_dir / "issues.csv")
        saved_files["issues"] = str(run_dir / "issues.csv")
        path = run_dir / "run_summary.json"
        report = {
            "status": status, "epochs_requested": int(epochs), "epochs_completed": len(history),
            "optimizer_steps": int(scheduler.last_epoch),
            "completed_epoch_optimizer_steps": history[-1]["optimizer_steps"] if history else 0,
            "best_epoch": best_epoch, "best_metrics": best_metrics,
            "stopped_early": stopped_early, "stop_reason": stop_reason,
            "early_stopping": dict(early_state),
            "saved_files": {**saved_files, "run_summary": str(path)}, "error": error,
        }
        atomic_json_save(report, path)
        saved_files["run_summary"] = str(path)

    if run_dir is not None:
        for name, value in (("feature_config", prepared["config"]), ("training_config", training_config)):
            path = run_dir / f"{name}.json"
            atomic_json_save(value, path)
            saved_files[name] = str(path)
        save_reports("running")
    try:
        for epoch in range(int(epochs)):
            train = train_spectrum_epoch(
                model, prepared, optimizer, epoch=epoch, batch_size=batch_size,
                seed=seed, max_grad_norm=max_grad_norm, scheduler=scheduler,
                show_progress=show_progress,
                global_step=updates, n_negatives=n_negatives,
                ranking_warmup_steps=ranking_warmup_steps,
                ranking_ramp_steps=ranking_ramp_steps,
            )
            updates += train["n_steps"]
            frames.append(train["df_issues"])
            validation = validate_spectrum_model(
                model, prepared, batch_size=batch_size,
                show_progress=show_progress,
            )
            frames.append(validation["df_issues"].assign(epoch=epoch))
            metrics = validation["metrics"]
            if not isfinite(metrics["mrr_at_25"]) or metrics["n_ranking_queries"] < 1:
                _fail("No nontrivial validation queries: MRR@25 is undefined and cannot select a checkpoint.", frames, "val", epoch)
            history.append({
                "epoch": epoch + 1, "optimizer_steps": updates,
                "train_loss": train["loss"], "train_bce": train["bce"],
                "train_ranking_loss": train["ranking_loss"],
                "ranking_weight": train["ranking_weight"], "temperature": train["temperature"],
                "negative_coverage": train["negative_coverage"],
                "val_mrr_at_25": metrics["mrr_at_25"], "val_top1": metrics["top1"],
                "val_ranking_queries": metrics["n_ranking_queries"],
                "val_ranking_coverage": metrics["ranking_coverage"],
                "val_observed_mrr_at_25": metrics["observed_mrr_at_25"],
                "val_observed_mrr_at_25_all": metrics["observed_mrr_at_25_all"],
                "val_observed_top1": metrics["observed_top1"],
                "val_observed_truth_coverage": metrics["observed_truth_coverage"],
                "val_observed_ranking_queries": metrics["n_observed_ranking_queries"],
                "val_observed_missing_mass_queries": metrics["n_observed_missing_mass_queries"],
                "val_observed_missing_truth_queries": metrics["n_observed_missing_truth_queries"],
                "val_structure_bce": metrics["structure_bce"],
                "val_structure_soft_tanimoto": metrics["structure_soft_tanimoto"],
                "train_spectra": train["n_spectra"], "val_spectra": metrics["n_spectra"],
                "val_structures": metrics["n_structures"], "learning_rate": train["learning_rate"],
            })
            improved = metrics["mrr_at_25"] > best_score
            if improved:
                best_score = metrics["mrr_at_25"]
                best_epoch, best_metrics = epoch + 1, metrics.copy()
                best_state = cpu_state_dict(model)
            if early_state["best_score"] is None or metrics["mrr_at_25"] > early_state["best_score"] + float(min_delta):
                early_state.update(best_score=float(metrics["mrr_at_25"]), bad_epochs=0)
            else:
                early_state["bad_epochs"] += 1
            early_triggered = bool(early_stop and early_state["bad_epochs"] >= int(patience))
            stopped_early = early_triggered and epoch + 1 < int(epochs)
            stop_reason = "early_stopping" if stopped_early else ("max_epochs" if epoch + 1 == epochs else None)
            history[-1].update(
                is_best=improved, early_stopping_bad_epochs=early_state["bad_epochs"],
                early_stopping_reference=early_state["best_score"], early_stopping_triggered=early_triggered,
            )
            if run_dir is not None:
                if improved or save_last:
                    model_config = {"ranking_temperature": float(model.ranking_temperature.detach())}
                    if hasattr(model, "dropout"):
                        model_config["dropout"] = float(model.dropout)
                    checkpoint = {
                        "checkpoint_version": 1, "model_class": type(model).__name__, "model_config": model_config,
                        "feature_config": deepcopy(prepared["config"]),
                        "feature_config_signature": prepared["feature_config_signature"],
                        "preparation_version": prepared["preparation_version"],
                        "training_config": deepcopy(training_config),
                        "epoch": epoch + 1, "global_step": updates,
                        "model_state_dict": best_state if improved else cpu_state_dict(model),
                        "metrics": metrics.copy(), "best_epoch": best_epoch, "best_score": best_score,
                        "early_stopping": dict(early_state),
                    }
                    if improved:
                        path = run_dir / "best.pt"
                        atomic_torch_save({**checkpoint, "kind": "best"}, path)
                        saved_files["best"] = str(path)
                    if save_last:
                        path = run_dir / "last.pt"
                        atomic_torch_save({
                            **checkpoint, "kind": "last", "optimizer_state_dict": optimizer.state_dict(),
                            "scheduler_state_dict": scheduler.state_dict(), "torch_rng_state": torch.get_rng_state(),
                            "cuda_rng_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [],
                        }, path)
                        saved_files["last"] = str(path)
                save_reports("early_stopped" if stopped_early else ("completed" if stop_reason else "running"))
            if verbose:
                tqdm.write(
                    f"Epoch {epoch + 1}/{epochs} | train BCE {train['bce']:.6f} | "
                    f"rank CE {train['ranking_loss']:.4f} | lambda {train['ranking_weight']:.3f} | "
                    f"tau {train['temperature']:.3f} | val MRR@25 {metrics['mrr_at_25']:.4f} "
                    f"(n={metrics['n_ranking_queries']}) | observed MRR@25 {metrics['observed_mrr_at_25']:.4f} | "
                    f"top-1 {metrics['top1']:.4f} | soft Tanimoto {metrics['structure_soft_tanimoto']:.4f} | "
                    f"val BCE {metrics['structure_bce']:.6f}",
                )
            if stopped_early:
                if verbose:
                    tqdm.write(f"Early stopping after epoch {epoch + 1}: no significant MRR@25 improvement for {patience} epochs; restoring epoch {best_epoch}.")
                break
    except BaseException as exc:
        if isinstance(exc, SpectrumTrainingError):
            frames.append(exc.df_issues)
            exc.df_issues = _issues_frame(frames)
        try:
            save_reports("interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                         error=f"{type(exc).__name__}: {exc}")
        except BaseException as report_error:
            exc.add_note(f"Could not save the failure report: {type(report_error).__name__}: {report_error}")
        raise
    model.load_state_dict(best_state)
    model.zero_grad(set_to_none=True)
    model.eval()
    return {
        "model": model, "best_state_dict": best_state, "best_epoch": best_epoch,
        "best_metrics": best_metrics, "df_history": pd.DataFrame(history),
        "df_issues": _issues_frame(frames), "feature_config": deepcopy(prepared["config"]),
        "training_config": training_config, "epochs_completed": len(history),
        "stopped_early": stopped_early, "stop_reason": stop_reason, "early_stopping": dict(early_state),
        "run_dir": str(run_dir) if run_dir is not None else None, "saved_files": saved_files,
    }
