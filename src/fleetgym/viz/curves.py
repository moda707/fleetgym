"""Learning curves (ADR 0027): returns and losses over training, train against validation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from matplotlib.axes import Axes
from matplotlib.figure import Figure

__all__ = ["plot_learning_curves"]

Curves = Mapping[str, Sequence[tuple[int, float]]]
_COLORS = {"train": "#4c78a8", "validation": "#e45756"}


def _draw(ax: Axes, curves: Curves, kind: str, scale: float) -> None:
    for split in ("train", "validation"):
        points = curves.get(f"{kind}/{split}", ())
        if points:
            steps, values = zip(*points, strict=True)
            scaled = [v * scale for v in values]
            ax.plot(steps, scaled, marker=".", label=split, color=_COLORS[split])
    ax.set_xlabel("training steps")
    ax.grid(alpha=0.3)
    if ax.get_legend_handles_labels()[0]:
        ax.legend()


def plot_learning_curves(
    curves: Curves,
    *,
    title: str | None = None,
    return_label: str = "episode return",
    return_scale: float = 1.0,
    axes: Sequence[Axes] | None = None,
) -> Figure:
    """Plot the return and the loss, train against validation, side by side.

    Parameters
    ----------
    curves
        ``LearningCurves.curves`` (keys ``return/train``, ``return/validation``, ``loss/train``,
        ``loss/validation``; missing keys are skipped).
    title
        Prefix of the two panel titles (for example the algorithm).
    return_label, return_scale
        Axis label of the return panel, and a factor applied to the returns (for example ``-1``
        to plot costs, or the reward scale of a wrapper to get back to the objective's units).
    axes
        Two axes to draw on (for example a row of a larger grid); by default a new figure, built
        without pyplot, so it works headless (a notebook shows it when it is a cell's last value).

    Returns
    -------
    matplotlib.figure.Figure
        The figure of the axes.
    """
    if axes is None:
        figure = Figure(figsize=(10, 3.6), layout="constrained")
        axes = list(figure.subplots(1, 2))
    if len(axes) != 2:
        raise ValueError(f"plot_learning_curves needs 2 axes, got {len(axes)}")
    prefix = f"{title}: " if title else ""
    _draw(axes[0], curves, "return", return_scale)
    axes[0].set_ylabel(return_label)
    axes[0].set_title(f"{prefix}objective")
    _draw(axes[1], curves, "loss", 1.0)
    axes[1].set_ylabel("critic loss")
    axes[1].set_title(f"{prefix}loss")
    figure = axes[0].get_figure()
    assert isinstance(figure, Figure)
    return figure
