"""Mass-indexed fingerprint variants for structure-level candidate ranking."""

from numbers import Real
import math

import numpy as np
import pandas as pd


class MassCandidatePool:
    """Keep every fingerprint/mass variant of each normalized structure key.

    Parameters
    ----------
    frame : pandas.DataFrame
        One row per (canonicalized_inchikey14, fingerprint, exact_mass), with
        exact_mass and split ('train' or 'val'). Structure keys may repeat.
        Additional descriptive columns are retained. Candidate IDs identify
        variants by positional row index, not distinct ranked structures.
    packed_fingerprints : array-like
        uint8-compatible packed binary fingerprints with shape (N, 256).

    Notes
    -----
    Masses are indexed in sorted order for inclusive ppm-window searches.
    The ppm denominator is the query mass. Candidate arrays are read-only;
    frame returns a copy, so callers cannot mutate the catalog by editing
    its display table. Fingerprints are unpacked only for requested IDs.
    """

    def __init__(self, frame: pd.DataFrame, packed_fingerprints):
        required = {"canonicalized_inchikey14", "exact_mass", "split"}
        if not isinstance(frame, pd.DataFrame) or not required.issubset(frame.columns):
            raise ValueError("Candidate frame requires structure keys, exact_mass and split.")
        keys = frame["canonicalized_inchikey14"].tolist()
        if (
            any(not isinstance(key, str) or not key or key != key.strip() for key in keys)
            or not frame["split"].isin(["train", "val"]).all()
        ):
            raise ValueError("Candidate keys must be nonempty strings with valid splits.")
        masses = frame["exact_mass"].to_numpy(dtype=np.float64, copy=True)
        if not np.isfinite(masses).all() or (masses <= 0).any():
            raise ValueError("Candidate exact masses must be finite and positive.")
        packed = np.asarray(packed_fingerprints)
        if (
            packed.shape != (len(frame), 256)
            or not np.issubdtype(packed.dtype, np.integer)
            or (packed < 0).any() or (packed > 255).any()
        ):
            raise ValueError("Packed candidate fingerprints must have shape (N, 256) and byte values.")
        self._frame = frame.reset_index(drop=True).copy(deep=True)
        self.keys = np.asarray(keys, dtype=str)
        self.masses = masses
        self.packed_fingerprints = packed.astype(np.uint8, copy=True)
        self.is_train = frame["split"].eq("train").to_numpy(dtype=bool, copy=True)
        self.key_to_indices = {}
        for i, key in enumerate(keys):
            self.key_to_indices.setdefault(key, []).append(i)
        self.key_to_indices = {
            key: np.asarray(ids, dtype=np.int64) for key, ids in self.key_to_indices.items()
        }
        self._sorted_ids = np.argsort(self.masses, kind="stable")
        self._sorted_masses = self.masses[self._sorted_ids]
        self._train_sorted_ids = self._sorted_ids[self.is_train[self._sorted_ids]]
        self._train_sorted_masses = self.masses[self._train_sorted_ids]
        for values in (
            self.keys, self.masses, self.packed_fingerprints, self.is_train,
            self._sorted_ids, self._sorted_masses,
            self._train_sorted_ids, self._train_sorted_masses,
            *self.key_to_indices.values(),
        ):
            values.setflags(write=False)

    def __len__(self):
        return len(self.keys)

    @property
    def frame(self) -> pd.DataFrame:
        """Return an independent descriptive candidate table."""
        return self._frame.copy(deep=True)

    def indices_within(self, mass: float, *, train_only: bool = False, ppm: float = 10.0) -> np.ndarray:
        """Return candidate IDs within an inclusive query-relative ppm window."""
        for name, value in (("mass", mass), ("ppm", ppm)):
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive.")
        if not isinstance(train_only, bool):
            raise TypeError("train_only must be a boolean.")
        if ppm >= 1e6:
            raise ValueError("ppm must be smaller than one million.")
        ids = self._train_sorted_ids if train_only else self._sorted_ids
        masses = self._train_sorted_masses if train_only else self._sorted_masses
        radius = float(mass) * float(ppm) * 1e-6
        # nextafter retains exact mathematical endpoints despite one-ulp rounding.
        lower = np.nextafter(float(mass) - radius, -np.inf)
        upper = np.nextafter(float(mass) + radius, np.inf)
        start = np.searchsorted(masses, lower, side="left")
        stop = np.searchsorted(masses, upper, side="right")
        return ids[start:stop].copy()

    def fingerprints(self, indices) -> np.ndarray:
        """Unpack selected candidate fingerprints to a uint8 (N, 2048) array."""
        values = np.asarray(indices)
        if values.ndim != 1 or (
            values.size and (
                not np.issubdtype(values.dtype, np.integer)
                or np.issubdtype(values.dtype, np.bool_)
                or (values < 0).any() or (values >= len(self)).any()
            )
        ):
            raise ValueError("Candidate IDs must be a one-dimensional sequence of in-range integers.")
        return np.unpackbits(self.packed_fingerprints[values.astype(np.int64)], axis=1)
