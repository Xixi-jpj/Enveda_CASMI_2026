import matplotlib.pyplot as plt
import numpy as np

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.typing import ArrayLike


def plot_mass_spectrum(
    ms2_mzs: ArrayLike,
    ms2_normalized_intensities: ArrayLike,
    *,
    title: str = "MS/MS spectrum",
    figsize: tuple[float, float] = (10, 4),
) -> tuple[Figure, Axes]:
    """Plot an MS/MS spectrum as vertical lines.

    Parameters
    ----------
    ms2_mzs : array-like
        One-dimensional array of finite, positive fragment m/z values.
    ms2_normalized_intensities : array-like
        One-dimensional array of finite intensities in [0, 1].
        Each intensity must correspond to the m/z at the same position.
    title : str, optional
        Title of the plot.
    figsize : tuple of float, optional
        Figure width and height in inches.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure containing the spectrum.
    ax : matplotlib.axes.Axes
        Axes containing the spectrum.

    Raises
    ------
    ValueError
        If the arrays are empty, not one-dimensional, have different
        lengths, or contain non-finite or out-of-range values.

    Notes
    -----
    Inputs are plotted without filtering, merging, or rescaling peaks.
    Input arrays are not modified. Call plt.show() to display the plot.
    """
    mzs = np.asarray(ms2_mzs, dtype=float)
    intensities = np.asarray(ms2_normalized_intensities, dtype=float)

    if mzs.ndim != 1 or intensities.ndim != 1:
        raise ValueError("Both inputs must be one-dimensional.")
    if mzs.size == 0 or intensities.size == 0:
        raise ValueError("Both inputs must be non-empty.")
    if mzs.size != intensities.size:
        raise ValueError("Both inputs must have the same length.")
    if not np.isfinite(mzs).all() or not np.isfinite(intensities).all():
        raise ValueError("Both inputs must contain only finite values.")
    if np.any(mzs <= 0):
        raise ValueError("All m/z values must be positive.")
    if np.any((intensities < 0) | (intensities > 1)):
        raise ValueError("Normalized intensities must be in [0, 1].")

    fig, ax = plt.subplots(figsize=figsize)
    ax.vlines(mzs, 0, intensities, colors="tab:blue", linewidths=1.0)
    ax.set_xlabel("m/z")
    ax.set_ylabel("Normalized intensity")
    ax.set_title(title)
    ax.set_ylim(0, 1.05)
    ax.margins(x=0.02)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()

    return fig, ax