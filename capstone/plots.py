"""The two data-inspection plots."""

import matplotlib.pyplot as plt

from .data import TARGET

BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    ax.set_axisbelow(True)


def failure_rate_by_type(data):
    """Bar chart: share of records that failed for each product type."""
    groups = data.groupby("type")[TARGET].agg(["mean", "sum", "size"]).loc[["L", "M", "H"]]
    fig, ax = plt.subplots(figsize=(6.4, 4.2), layout="constrained")
    bars = ax.bar(groups.index, groups["mean"] * 100, width=0.5, color=BLUE)
    for bar, (_, row) in zip(bars, groups.iterrows()):
        ax.annotate(
            f"{row['mean']:.1%}\n{int(row['sum'])} of {int(row['size']):,}",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 5), textcoords="offset points", ha="center", color=INK, fontsize=9,
        )
    ax.set_ylim(0, groups["mean"].max() * 100 * 1.25)
    ax.set_xlabel("Product type")
    ax.set_ylabel("Records with a failure (%)")
    ax.set_title("Failure rate by product type", loc="left", color=INK)
    _style(ax)
    return fig


def speed_and_torque(data):
    """Scatter plot: where failures sit in rotational speed and torque."""
    fig, ax = plt.subplots(figsize=(7.2, 4.8), layout="constrained")
    for label, name, colour, size, alpha in [
        (0, "No failure", BLUE, 10, 0.25),
        (1, "Failure", ORANGE, 30, 1.0),
    ]:
        part = data[data[TARGET] == label]
        ax.scatter(
            part["rotational_speed_rpm"], part["torque_nm"], s=size, alpha=alpha, color=colour,
            edgecolors="white" if label else "none", linewidths=0.6 if label else 0,
            label=f"{name} ({len(part):,})",
        )
    ax.set_xlabel("Rotational speed (rpm)")
    ax.set_ylabel("Torque (Nm)")
    ax.set_title("Failures by rotational speed and torque", loc="left", color=INK)
    legend = ax.legend(frameon=False, labelcolor=INK)
    for handle in legend.legend_handles:
        handle.set_alpha(1)
        handle.set_sizes([36])
    ax.grid(color=GRID, linewidth=0.8)
    _style(ax)
    return fig
