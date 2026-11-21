"""Mass-restricted candidate ranking and fingerprint ranking losses."""

from numbers import Integral, Real

import numpy as np
import torch
from torch.nn import functional as F


def _nonnegative_integer(name, value, *, positive=False):
    if (
        isinstance(value, bool) or not isinstance(value, Integral)
        or value < (1 if positive else 0)
    ):
        qualifier = "positive" if positive else "nonnegative"
        raise ValueError(f"{name} must be a {qualifier} integer.")


def _matching_variant_ids(pool, query_mass, *, train_only, ppm):
    """Union variant IDs from one or several closed mass windows."""
    if isinstance(ppm, bool) or not isinstance(ppm, Real) or not np.isfinite(ppm) or ppm <= 0:
        raise ValueError("ppm must be finite and positive.")
    masses = np.asarray(query_mass, dtype=np.float64)
    if masses.ndim == 0:
        masses = masses.reshape(1)
    if masses.ndim != 1 or masses.size == 0 or not np.isfinite(masses).all() or (masses <= 0).any():
        raise ValueError("A query must contain one or more finite positive exact masses.")
    matches = [
        np.asarray(pool.indices_within(float(mass), train_only=train_only, ppm=float(ppm)), dtype=np.int64)
        for mass in np.unique(masses)
    ]
    return np.unique(np.concatenate(matches))


def ranking_loss_weight(global_step, *, warmup_steps=3000, ramp_steps=2000):
    """Return ranking weight for the next optimizer update.

    Parameters
    ----------
    global_step : int
        Number of completed updates, continuing across epoch boundaries.
    warmup_steps, ramp_steps : int, default 3000, 2000
        Updates with zero ranking weight, followed by a positive number of
        linear-ramp updates. By default update 3000 has weight 0, update
        3001 has weight 0.0005 and update 5000 has weight 1.

    Returns
    -------
    weight : float
        clip((global_step + 1 - warmup_steps) / ramp_steps, 0, 1).
    """
    _nonnegative_integer("global_step", global_step)
    _nonnegative_integer("warmup_steps", warmup_steps)
    _nonnegative_integer("ramp_steps", ramp_steps, positive=True)
    return float(np.clip((int(global_step) + 1 - int(warmup_steps)) / int(ramp_steps), 0.0, 1.0))


def sample_mass_negatives(
    pool, query_keys, query_masses, positive_fingerprints, *, rng,
    n_negatives=31, ppm=10.0,
):
    """Sample distinct training structures from each query's mass windows.

    Parameters
    ----------
    pool : MassCandidatePool
        Audited variant pool exposing keys, packed_fingerprints, is_train,
        indices_within and fingerprints. A key may have several variants.
    query_keys : sequence of str
        True structure key for each spectrum.
    query_masses : sequence
        One exact mass or a one-dimensional sequence of exact masses per
        spectrum. Multiple windows are combined before grouping by key.
    positive_fingerprints : array-like, shape (B, 2048)
        Each spectrum's own binary label, not a representative pool label.
    rng : numpy.random.Generator
        Local generator controlling structure and variant selection.
    n_negatives : int, default 31
        Maximum distinct negative keys per spectrum. Sampling is without
        replacement; fewer eligible keys are retained without duplication.
    ppm : float, default 10
        Positive mass-window tolerance passed to the pool index.

    Returns
    -------
    negatives : dict
        fingerprints is uint8 (B, n_negatives, 2048); mask is boolean
        (B, n_negatives), with True for usable negatives. candidate_ids is
        int64 (B, n_negatives), containing variant IDs and -1 for padding.

    Notes
    -----
    Validation structures and the true key are excluded. If any mass-matched
    variant of a candidate key has the positive fingerprint, that entire key
    is excluded. For each selected key, one of its matching variants is
    sampled uniformly. Empty candidate sets leave the entire row masked.
    """
    _nonnegative_integer("n_negatives", n_negatives)
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator.")
    positives = np.asarray(positive_fingerprints)
    if positives.ndim != 2 or positives.shape[1] != 2048:
        raise ValueError("positive_fingerprints must have shape (B, 2048).")
    if not np.isin(positives, [0, 1]).all():
        raise ValueError("positive_fingerprints must contain finite binary labels.")
    keys = list(query_keys)
    masses = list(query_masses)
    if len(keys) != len(positives) or len(masses) != len(keys):
        raise ValueError("Query keys, masses and fingerprints must have equal batch lengths.")
    if any(not isinstance(key, str) or not key or key != key.strip() for key in keys):
        raise ValueError("Query keys must be nonempty, whitespace-trimmed strings.")
    if isinstance(ppm, bool) or not isinstance(ppm, Real) or not np.isfinite(ppm) or ppm <= 0:
        raise ValueError("ppm must be finite and positive.")

    pool_keys = np.asarray(pool.keys)
    packed_pool = np.asarray(pool.packed_fingerprints, dtype=np.uint8)
    train_mask = np.asarray(pool.is_train, dtype=bool)
    packed_positive = np.packbits(positives.astype(np.uint8, copy=False), axis=1)
    count = int(n_negatives)
    fingerprints = np.zeros((len(keys), count, 2048), dtype=np.uint8)
    mask = np.zeros((len(keys), count), dtype=bool)
    candidate_ids = np.full((len(keys), count), -1, dtype=np.int64)

    for row, (key, query_mass) in enumerate(zip(keys, masses)):
        ids = _matching_variant_ids(pool, query_mass, train_only=True, ppm=ppm)
        # Keep the training-only restriction explicit even for custom pools.
        ids = ids[train_mask[ids] & (pool_keys[ids] != key)]
        if not len(ids) or not count:
            continue
        matching_keys = pool_keys[ids]
        identical = np.all(packed_pool[ids] == packed_positive[row], axis=1)
        if identical.any():
            blocked_keys = np.unique(matching_keys[identical])
            ids = ids[~np.isin(matching_keys, blocked_keys)]
            matching_keys = pool_keys[ids]
        unique_keys, group_ids = np.unique(matching_keys, return_inverse=True)
        size = min(count, len(unique_keys))
        if not size:
            continue
        selected_groups = rng.choice(len(unique_keys), size=size, replace=False)
        selected_ids = np.asarray([
            rng.choice(ids[group_ids == group]) for group in selected_groups
        ], dtype=np.int64)
        fingerprints[row, :size] = pool.fingerprints(selected_ids)
        candidate_ids[row, :size] = selected_ids
        mask[row, :size] = True
    return {"fingerprints": fingerprints, "mask": mask, "candidate_ids": candidate_ids}


def ranking_cross_entropy(
    logits, targets, negative_fingerprints, negative_mask, temperature,
):
    """Compute batch-mean positive-versus-negative fingerprint cross entropy.

    Parameters
    ----------
    logits, targets : torch.Tensor, shape (B, 2048)
        Predicted floating logits and each spectrum's own binary label.
    negative_fingerprints : array-like, shape (B, K, 2048)
        Binary candidate fingerprints. Padding entries are ignored.
    negative_mask : array-like of bool, shape (B, K)
        True marks a usable negative; False marks padding.
    temperature : positive scalar or torch.Tensor
        Finite scalar dividing candidate scores. Tensor gradients are kept.

    Returns
    -------
    loss : torch.Tensor
        Scalar mean over all B spectra, including zero contributions from
        spectra without a negative. The positive score is always column 0.
        Empty batches return a differentiable zero.
    """
    if (
        not isinstance(logits, torch.Tensor) or not logits.is_floating_point()
        or logits.ndim != 2 or logits.shape[1] != 2048
        or not torch.isfinite(logits).all()
    ):
        raise ValueError("logits must be finite floating tensors of shape (B, 2048).")
    targets = torch.as_tensor(targets, device=logits.device, dtype=logits.dtype)
    negatives = torch.as_tensor(negative_fingerprints, device=logits.device, dtype=logits.dtype)
    mask = torch.as_tensor(negative_mask, device=logits.device)
    if targets.shape != logits.shape or not ((targets == 0) | (targets == 1)).all():
        raise ValueError("targets must be binary and match logits.shape.")
    if negatives.ndim != 3 or negatives.shape[0] != logits.shape[0] or negatives.shape[2] != 2048:
        raise ValueError("negative_fingerprints must have shape (B, K, 2048).")
    if mask.dtype != torch.bool or mask.shape != negatives.shape[:2]:
        raise ValueError("negative_mask must be boolean with shape (B, K).")
    negatives = negatives.masked_fill(~mask.unsqueeze(-1), 0)
    if not ((negatives == 0) | (negatives == 1)).all():
        raise ValueError("Usable negative fingerprints must contain finite binary labels.")
    tau = torch.as_tensor(temperature, device=logits.device, dtype=logits.dtype)
    if tau.numel() != 1 or not torch.isfinite(tau).all() or not (tau > 0).all():
        raise ValueError("temperature must be one finite positive scalar.")
    tau = tau.reshape(())
    if not logits.shape[0]:
        return logits.sum() * 0.0
    positive_scores = (logits * targets).sum(dim=1, keepdim=True)
    negative_scores = (negatives * logits.unsqueeze(1)).sum(dim=2)
    scores = torch.cat((positive_scores, negative_scores), dim=1) / tau
    usable = torch.cat((
        torch.ones((len(logits), 1), device=logits.device, dtype=torch.bool), mask,
    ), dim=1)
    # Mask after division: dividing padded -inf by a learned tau can give
    # nonfinite temperature gradients even when the padding has zero weight.
    scores = scores.masked_fill(~usable, -torch.inf)
    return F.cross_entropy(scores, torch.zeros(len(logits), device=logits.device, dtype=torch.long))


def rank_mass_candidates(pool, logits, true_key, query_mass, *, ppm=10.0, cutoff=25):
    """Rank mass-matched structures using each key's highest variant score.

    Parameters
    ----------
    pool : MassCandidatePool
        Training plus validation variant pool. Different keys with identical
        fingerprints remain distinct evaluation candidates.
    logits : array-like, shape (2048,)
        Query logits, usually averaged across a validation structure's spectra.
    true_key : str
        The true normalized structure key, which must occur in the windows.
    query_mass : float or sequence of float
        One or more positive exact masses. Matching variant IDs from all
        windows are unioned before grouping by structure key.
    ppm : float, default 10
        Mass tolerance passed to the pool index.
    cutoff : int, default 25
        Maximum average rank receiving reciprocal-rank credit.

    Returns
    -------
    ranking : dict
        n_candidates counts distinct matching keys. rank is the mean of the
        occupied positions for all exactly tied scores. reciprocal_rank_at_25
        is 1/rank within cutoff and zero outside it. top1 is 1 only for an
        untied first place (average rank 1), otherwise 0. The caller excludes
        n_candidates < 2 queries when aggregating the primary MRR.

    Notes
    -----
    A key's score is max(candidate_fingerprint dot logits) over its
    mass-matched variants. All scores use float64, without a sigmoid or
    threshold. Average ties are resolved before the rank cutoff is applied.
    A missing true key is an error; no positive candidate is fabricated.
    """
    _nonnegative_integer("cutoff", cutoff, positive=True)
    values = np.asarray(logits, dtype=np.float64)
    if values.shape != (2048,) or not np.isfinite(values).all():
        raise ValueError("logits must contain 2048 finite values.")
    if not isinstance(true_key, str) or not true_key or true_key != true_key.strip():
        raise ValueError("true_key must be a nonempty, whitespace-trimmed string.")
    ids = _matching_variant_ids(pool, query_mass, train_only=False, ppm=ppm)
    matching_keys = np.asarray(pool.keys)[ids]
    keys, group_ids = np.unique(matching_keys, return_inverse=True)
    true_positions = np.flatnonzero(keys == true_key)
    if not len(true_positions):
        raise ValueError("The true structure is absent from the mass-filtered candidate pool.")
    scores = np.full(len(keys), -np.inf, dtype=np.float64)
    for start in range(0, len(ids), 512):
        fingerprints = np.asarray(pool.fingerprints(ids[start:start + 512]), dtype=np.float64)
        variant_scores = fingerprints @ values
        if not np.isfinite(variant_scores).all():
            raise ValueError("Candidate fingerprint scores must be finite.")
        np.maximum.at(scores, group_ids[start:start + 512], variant_scores)
    true_score = scores[true_positions[0]]
    higher = int(np.count_nonzero(scores > true_score))
    tied = int(np.count_nonzero(scores == true_score))
    rank = float(1 + higher + (tied - 1) / 2)
    return {
        "n_candidates": len(keys), "rank": rank,
        "reciprocal_rank_at_25": 1.0 / rank if rank <= int(cutoff) else 0.0,
        "top1": float(rank == 1.0),
    }


def soft_tanimoto(probabilities, targets):
    """Return per-spectrum Tanimoto using probabilities and binary labels.

    Parameters
    ----------
    probabilities : torch.Tensor, shape (B, F)
        Finite floating scores in [0, 1], normally sigmoid(logits).
    targets : array-like, shape (B, F)
        Binary fingerprint labels. No prediction threshold is applied.

    Returns
    -------
    similarity : torch.Tensor, shape (B,)
        sum(p*y) / (sum(p) + sum(y) - sum(p*y)). When both vectors are
        entirely zero, the result is 1.
    """
    if (
        not isinstance(probabilities, torch.Tensor) or not probabilities.is_floating_point()
        or probabilities.ndim != 2 or not torch.isfinite(probabilities).all()
        or (probabilities < 0).any() or (probabilities > 1).any()
    ):
        raise ValueError("probabilities must be a finite floating matrix in [0, 1].")
    labels = torch.as_tensor(targets, device=probabilities.device, dtype=probabilities.dtype)
    if labels.shape != probabilities.shape or not ((labels == 0) | (labels == 1)).all():
        raise ValueError("targets must be binary and match probabilities.shape.")
    intersection = (probabilities * labels).sum(dim=1)
    union = probabilities.sum(dim=1) + labels.sum(dim=1) - intersection
    return torch.where(
        union > 0,
        intersection / union.clamp_min(torch.finfo(probabilities.dtype).tiny),
        torch.ones_like(union),
    )
