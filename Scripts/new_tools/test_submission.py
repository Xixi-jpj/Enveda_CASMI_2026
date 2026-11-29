"""Score ranked validation submissions with the project's official structure key."""

from numbers import Integral
import re

import pandas as pd
from rdkit import rdBase
from tqdm.auto import tqdm

if __package__:
    from .official_ik14 import official_ik14
else:
    from official_ik14 import official_ik14


__all__ = ["score_submission", "SubmissionScoringError"]

_ISSUE_COLUMNS = (
    "molecule_id", "row_position", "row_index", "rank", "issue_code",
    "action", "message", "smiles",
)
_SCORE_COLUMNS = (
    "molecule_id", "true_inchikey14", "n_spectra", "n_candidates",
    "n_valid_candidates", "first_hit_rank", "reciprocal_rank", "hit25",
    "top1", "candidate_inchikey14",
)


class SubmissionScoringError(ValueError):
    """Expose input problems before calculating an ambiguous validation score."""

    def __init__(self, issues):
        self.df_issues = pd.DataFrame(issues, columns=_ISSUE_COLUMNS)
        codes = sorted(self.df_issues["issue_code"].unique())
        super().__init__(
            f"Submission scoring input has {len(issues)} issue(s): {', '.join(codes)}. "
            "Inspect exception.df_issues; no score was calculated."
        )


def _valid_id(value):
    return ((isinstance(value, str) and bool(value.strip()))
            or (isinstance(value, Integral) and not isinstance(value, bool)))


def _valid_key(value):
    return isinstance(value, str) and re.fullmatch(r"[A-Z]{14}", value) is not None


def _issue(issues, code, message, *, molecule_id=None, row_position=None,
           row_index=None, rank=None, action="block_scoring", smiles=None):
    issues.append({
        "molecule_id": molecule_id, "row_position": row_position,
        "row_index": row_index, "rank": rank, "issue_code": code,
        "action": action, "message": str(message), "smiles": smiles,
    })


def _check_frame(frame, required, name):
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"{name} must be a pandas DataFrame.")
    if not frame.columns.is_unique:
        raise ValueError(f"{name} must have unique column names.")
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise KeyError(f"Missing columns in {name}: {missing}.")


def score_submission(
    df_predictions,
    df_finalval,
    *,
    molecule_id_col="molecule_id",
    smiles_col="smiles",
    truth_key_col="cleaned_inchikey14",
    truth_id_col=None,
    show_progress=True,
    verbose=True,
):
    """Calculate molecule-weighted MRR@25 from two in-memory DataFrames.

    Parameters
    ----------
    df_predictions : pandas.DataFrame
        predict_submission output: one row per molecule ID and an ordered,
        semicolon-separated SMILES string containing at most 25 candidates.
        Prediction IDs must cover exactly the truth IDs, with no duplicates.
    df_finalval : pandas.DataFrame
        Validation spectra with the columns selected by truth_id_col and
        truth_key_col. Multiple spectra sharing a truth ID contribute one
        score, not extra weight. Separate IDs remain separate queries even
        when they share a structure key. Different true keys under one ID
        are rejected.
    molecule_id_col, smiles_col : str
        Prediction column names. Original list order determines candidate rank.
    truth_key_col : str, default 'cleaned_inchikey14'
        Column in df_finalval containing the true InChIKey14 used for chemical
        matching. It is independent of the molecule ID column. Keys are not
        recomputed from a SMILES column and must contain 14 uppercase letters.
    truth_id_col : str or None, default None
        Column in df_finalval used to group spectra and join prediction IDs.
        Its values must match df_predictions[molecule_id_col]. Set a column
        name to use independent query IDs; None explicitly reuses truth_key_col
        for IDs, preserving the original default. No column is inferred from
        row order or selected automatically merely because molecule_id exists.
    show_progress, verbose : bool
        Show unique-SMILES conversion progress and print the final score/counts.

    Returns
    -------
    result : dict
        mrr25, top1_accuracy and hit_rate25 are fractions in [0, 1]. Counts
        include n_molecules, n_hits25, n_misses25, n_invalid_candidates and
        n_duplicate_candidates. df_scores contains one row per truth molecule,
        in first truth occurrence order, with first_hit_rank (nullable integer),
        reciprocal_rank, candidate keys and the number of associated spectra.
        df_issues records empty/invalid/duplicate candidate slots. Additional
        metadata records the helper, RDKit version and conversion cache size.

    Notes
    -----
    Every distinct nonempty prediction SMILES is passed directly to the existing
    official_ik14() function, once per call. The result is cached and reused for
    every occurrence. No additional standardization, fingerprint computation,
    model inference or candidate reranking is performed here.

    A first match at rank r contributes 1/r; no match in the submitted list
    contributes 0. All truth molecules are included, including single-candidate
    queries. Duplicate and invalid candidates KEEP their original positions.
    Empty strings are allowed for local zero-candidate evaluation and score 0;
    this does not certify acceptance of that CSV by Kaggle. Internal empty slots
    and unparseable SMILES are nonmatches and are recorded, not silently removed.
    Null prediction cells, more than 25 slots, ambiguous truth and missing/extra/
    duplicate IDs raise SubmissionScoringError with df_issues before scoring.
    Inputs are not modified and no files are read or written by this function.

    Examples
    --------
    Use one truth column as both the query ID and the true structure key:
    >>> result = score_submission(df_predictions, df_finalval,
    ...     truth_id_col="cleaned_inchikey14", truth_key_col="cleaned_inchikey14")

    Use independent molecule IDs and true structure keys:
    >>> result = score_submission(df_predictions, df_finalval,
    ...     molecule_id_col="molecule_id", truth_id_col="molecule_id",
    ...     truth_key_col="cleaned_inchikey14")
    """
    for name, value in (("molecule_id_col", molecule_id_col), ("smiles_col", smiles_col),
                        ("truth_key_col", truth_key_col)):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a nonempty column name.")
    if truth_id_col is None:
        truth_id_col = truth_key_col
    if not isinstance(truth_id_col, str) or not truth_id_col.strip():
        raise ValueError("truth_id_col must be a nonempty column name or None.")
    if molecule_id_col == smiles_col:
        raise ValueError("Prediction ID and SMILES columns must be different.")
    if not isinstance(show_progress, bool) or not isinstance(verbose, bool):
        raise TypeError("show_progress and verbose must be boolean.")
    _check_frame(df_predictions, (molecule_id_col, smiles_col), "df_predictions")
    _check_frame(df_finalval, (truth_id_col, truth_key_col), "df_finalval")
    if df_finalval.empty:
        raise ValueError("df_finalval is empty; MRR@25 has no defined denominator.")

    issues, truths, predictions = [], {}, {}
    for position, (identity, key) in enumerate(zip(df_finalval[truth_id_col], df_finalval[truth_key_col])):
        context = {"molecule_id": identity, "row_position": position, "row_index": df_finalval.index[position]}
        if not _valid_id(identity):
            _issue(issues, "invalid_truth_id", "Truth ID must be a nonempty string or integer.", **context)
            continue
        if not _valid_key(key):
            _issue(issues, "invalid_truth_key", "Truth key must contain exactly 14 uppercase letters.", **context)
            continue
        if identity in truths:
            if truths[identity]["key"] != key:
                _issue(issues, "conflicting_truth_keys", "One molecule ID has multiple true structure keys.", **context)
            truths[identity]["n_spectra"] += 1
        else:
            truths[identity] = {"key": key, "n_spectra": 1}

    for position, (identity, raw) in enumerate(zip(df_predictions[molecule_id_col], df_predictions[smiles_col])):
        context = {"molecule_id": identity, "row_position": position, "row_index": df_predictions.index[position]}
        if not _valid_id(identity):
            _issue(issues, "invalid_prediction_id", "Prediction ID must be a nonempty string or integer.", **context)
            continue
        if identity in predictions:
            _issue(issues, "duplicate_prediction_id", "Expected exactly one prediction row per molecule ID.", **context)
        if not isinstance(raw, str):
            _issue(issues, "invalid_prediction_string", "Prediction must be a SMILES string; use an empty string for zero candidates.", **context)
            candidates = []
        else:
            candidates = [part.strip() for part in raw.split(";")] if raw.strip() else []
            if len(candidates) > 25:
                _issue(issues, "too_many_candidates", f"Found {len(candidates)} slots; at most 25 are allowed.", **context)
        if identity not in predictions:
            predictions[identity] = {"candidates": candidates, **context}
        if identity not in truths:
            _issue(issues, "unexpected_prediction_id", "Prediction ID is absent from the validation truth.", **context)
    for identity in truths:
        if identity not in predictions:
            _issue(issues, "missing_prediction", "Validation molecule has no prediction row.", molecule_id=identity)
    if issues:
        raise SubmissionScoringError(issues)

    unique_smiles = dict.fromkeys(
        smiles for prediction in predictions.values() for smiles in prediction["candidates"] if smiles
    )
    key_cache = {}
    for smiles in tqdm(unique_smiles, desc="Score submission SMILES", unit="SMILES", disable=not show_progress):
        # The existing helper owns all chemistry decisions, including order of
        # stereo removal and tautomer canonicalization. Do not duplicate it.
        try:
            with rdBase.BlockLogs():
                key = official_ik14(smiles)
            key_cache[smiles] = key if _valid_key(key) else None
        except (ValueError, RuntimeError, TypeError, OverflowError):
            key_cache[smiles] = None

    scores = []
    invalid_count = duplicate_count = empty_count = 0
    for identity, truth in truths.items():
        prediction = predictions[identity]
        candidates = prediction["candidates"]
        context = {name: prediction[name] for name in ("molecule_id", "row_position", "row_index")}
        keys, seen, first_hit = [], set(), None
        if not candidates:
            _issue(issues, "empty_prediction", "No candidates submitted; this molecule contributes zero.",
                   **context, action="score_zero")
        for rank, smiles in enumerate(candidates, start=1):
            key = key_cache.get(smiles)
            keys.append(key)
            if not smiles:
                empty_count += 1
                _issue(issues, "empty_candidate", "Empty candidate slot remains in its original rank and cannot match.",
                       **context, rank=rank, smiles=smiles, action="keep_rank_nonmatch")
            elif key is None:
                invalid_count += 1
                _issue(issues, "invalid_smiles", "official_ik14 did not produce a valid structure key; the slot cannot match.",
                       **context, rank=rank, smiles=smiles, action="keep_rank_nonmatch")
            elif key in seen:
                duplicate_count += 1
                _issue(issues, "duplicate_candidate", "This structure key already appears earlier; its position is not removed.",
                       **context, rank=rank, smiles=smiles, action="keep_rank")
            if key is not None:
                seen.add(key)
                if key == truth["key"] and first_hit is None:
                    first_hit = rank
        scores.append({
            "molecule_id": identity, "true_inchikey14": truth["key"],
            "n_spectra": truth["n_spectra"], "n_candidates": len(candidates),
            "n_valid_candidates": sum(key is not None for key in keys),
            "first_hit_rank": first_hit,
            "reciprocal_rank": 0.0 if first_hit is None else 1.0 / first_hit,
            "hit25": first_hit is not None, "top1": first_hit == 1,
            "candidate_inchikey14": keys,
        })
    df_scores = pd.DataFrame(scores, columns=_SCORE_COLUMNS)
    df_scores["first_hit_rank"] = pd.array(df_scores["first_hit_rank"], dtype="Int64")
    result = {
        "mrr25": float(df_scores["reciprocal_rank"].mean()),
        "top1_accuracy": float(df_scores["top1"].mean()),
        "hit_rate25": float(df_scores["hit25"].mean()),
        "n_molecules": len(df_scores), "n_hits25": int(df_scores["hit25"].sum()),
        "n_misses25": int((~df_scores["hit25"]).sum()),
        "n_invalid_candidates": invalid_count, "n_duplicate_candidates": duplicate_count,
        "n_empty_candidate_slots": empty_count, "n_unique_smiles_evaluated": len(key_cache),
        "rdkit_version": rdBase.rdkitVersion, "key_function": "official_ik14.official_ik14",
        "df_scores": df_scores, "df_issues": pd.DataFrame(issues, columns=_ISSUE_COLUMNS),
    }
    if verbose:
        print(f"MRR@25: {result['mrr25']:.6f} | top-1: {result['top1_accuracy']:.6f} | hit@25: {result['hit_rate25']:.6f}")
        print(f"Validation: {len(df_finalval):,} spectra -> {len(df_scores):,} equally weighted molecules; "
              f"hits {result['n_hits25']:,}; misses {result['n_misses25']:,}.")
        print(f"Official key conversions: {len(key_cache):,} unique SMILES; "
              f"invalid slots {invalid_count:,}; duplicate structures {duplicate_count:,}; empty slots {empty_count:,}.")
    return result
