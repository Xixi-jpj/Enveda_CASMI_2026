"""Write isolated training runs and atomically replace their small artifacts."""

from collections import OrderedDict
from collections.abc import Mapping
from datetime import date, datetime, timezone
import json
import math
import os
from pathlib import Path
import tempfile
from uuid import uuid4

import numpy as np
import pandas as pd
import torch


def _path(value, name: str) -> Path:
    """Require an explicit nonempty local path without supplying a default."""
    if not isinstance(value, (str, os.PathLike)):
        raise TypeError(f"{name} must be a path string or os.PathLike object.")
    raw = os.fspath(value)
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"{name} must be a nonempty text path.")
    return Path(raw).expanduser().absolute()


def create_run_directory(save_dir) -> Path:
    """Create one unique experiment directory under the requested save root.

    Parameters
    ----------
    save_dir : str or os.PathLike
        Explicit root for training outputs. Missing parents are created.
        The training caller handles None as disabled saving and must not call
        this helper with None. Existing experiments are never selected again.

    Returns
    -------
    run_dir : pathlib.Path
        Absolute child path named with a UTC timestamp and a UUID suffix.
        The directory is created exclusively; an existing child is not reused.
        Creation and permission failures propagate to the training caller.
    """
    root = _path(save_dir, "save_dir")
    root.mkdir(parents=True, exist_ok=True)
    for _ in range(10):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        run_dir = root / f"run_{stamp}_{uuid4().hex}"
        try:
            run_dir.mkdir(exist_ok=False)
        except FileExistsError:
            continue
        return run_dir
    raise FileExistsError("Could not create a unique training directory after ten attempts.")


def cpu_tree(value, *, clone: bool = True):
    """Copy a checkpoint tree to CPU using weights-only-loadable containers.

    Parameters
    ----------
    value : tensor, mapping, sequence or scalar
        Model/optimizer/scheduler state or checkpoint metadata. Tensors are
        detached and moved to CPU. Mappings, lists and tuples are traversed;
        NumPy values become ordinary Python scalars/lists and paths become
        strings. DataFrames, modules and other arbitrary objects are rejected.
    clone : bool, default True
        Clone CPU tensor storage too, so the result is an independent snapshot
        of a model that will keep training. False avoids a redundant copy when
        writing an already captured snapshot synchronously. The caller must
        not mutate the source until a noncloning write has finished.

    Returns
    -------
    state
        CPU tensor tree with plain metadata. OrderedDict state_dict metadata
        is retained for PyTorch module-version handling. Input is not modified.
    """
    if not isinstance(clone, bool):
        raise TypeError("clone must be a boolean.")
    if isinstance(value, torch.Tensor):
        result = value.detach().cpu()
        return result.clone() if clone else result
    if isinstance(value, np.ndarray):
        return cpu_tree(value.tolist(), clone=clone)
    if isinstance(value, np.generic):
        return cpu_tree(value.item(), clone=clone)
    if isinstance(value, Mapping):
        result = OrderedDict() if isinstance(value, OrderedDict) else {}
        for key, child in value.items():
            if isinstance(key, np.generic):
                key = key.item()
            if not isinstance(key, (str, int, float, bool, bytes, type(None))):
                raise TypeError(f"Unsupported checkpoint mapping key: {type(key).__name__}.")
            result[key] = cpu_tree(child, clone=clone)
        if isinstance(value, OrderedDict) and hasattr(value, "_metadata"):
            result._metadata = cpu_tree(value._metadata, clone=clone)
        return result
    if isinstance(value, list):
        return [cpu_tree(child, clone=clone) for child in value]
    if isinstance(value, tuple):
        return tuple(cpu_tree(child, clone=clone) for child in value)
    if isinstance(value, os.PathLike):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool, bytes)):
        return value
    raise TypeError(f"Unsupported checkpoint value: {type(value).__name__}.")


def cpu_state_dict(model: torch.nn.Module) -> dict:
    """Capture model parameters and buffers as an independent CPU snapshot."""
    if not isinstance(model, torch.nn.Module):
        raise TypeError("model must be a torch.nn.Module.")
    return cpu_tree(model.state_dict(), clone=True)


def _json_value(value):
    """Convert scalar metadata to strict JSON, representing missing values by null."""
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, Mapping):
        result = {}
        for key, child in value.items():
            if not isinstance(key, str):
                raise TypeError("JSON metadata mapping keys must be strings.")
            result[key] = _json_value(child)
        return result
    if isinstance(value, (list, tuple)):
        return [_json_value(child) for child in value]
    if isinstance(value, os.PathLike):
        return str(value)
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    raise TypeError(f"Unsupported JSON metadata value: {type(value).__name__}.")


def _atomic_write(path, writer, *, binary: bool) -> Path:
    """Write beside the target and replace it only after a complete flush."""
    target = _path(path, "path")
    if not target.parent.is_dir():
        raise FileNotFoundError(f"Artifact parent directory does not exist: {target.parent}")
    temporary = None
    try:
        options = {} if binary else {"encoding": "utf-8", "newline": ""}
        with tempfile.NamedTemporaryFile(
            mode="wb" if binary else "w", dir=target.parent,
            prefix=f".{target.name}.", suffix=".tmp", delete=False, **options,
        ) as handle:
            temporary = Path(handle.name)
            writer(handle)
            handle.flush()
            os.fsync(handle.fileno())
        # Closing the handle first is necessary for replacement on Windows.
        os.replace(temporary, target)
        temporary = None
    except BaseException as exc:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError as cleanup_error:
                exc.add_note(f"Could not remove this write's temporary file {temporary}: {cleanup_error}")
        raise
    return target


def atomic_torch_save(payload, path) -> Path:
    """Atomically save CPU state tensors and metadata to a checkpoint path.

    The parent directory must already exist. Supported payloads follow
    cpu_tree; no model object, DataFrame or source dataset is serialized.
    Existing checkpoint bytes survive a serialization or replacement failure.
    Errors propagate; only this operation's temporary file is cleaned up.
    """
    state = cpu_tree(payload, clone=False)
    return _atomic_write(path, lambda handle: torch.save(state, handle), binary=True)


def atomic_json_save(payload, path) -> Path:
    """Atomically write UTF-8 JSON metadata, converting NaN/Inf to null.

    NumPy scalars/arrays, paths and dates are normalized. DataFrames, tensors
    and unsupported objects raise before the target is replaced. JSON never
    contains nonstandard NaN or Infinity tokens. The parent must exist.
    """
    state = _json_value(payload)

    def write(handle):
        json.dump(state, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")

    return _atomic_write(path, write, binary=False)


def atomic_csv_save(frame: pd.DataFrame, path) -> Path:
    """Atomically write a history/issue table as UTF-8 CSV without its index.

    Use explicit columns for original spectrum indices and row positions;
    pandas' display index is not exported. Missing values use empty fields.
    Source DataFrames are not changed. The target's parent must exist.
    """
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame.")
    return _atomic_write(path, lambda handle: frame.to_csv(handle, index=False), binary=False)
