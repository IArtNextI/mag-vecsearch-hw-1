"""Charts for the README. Run with ``uv run python -m hw2.plots``."""

from collections.abc import Callable, Sequence
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.ticker import FuncFormatter, NullFormatter

from hw2.data import RESULTS_DIR, ROOT, read_jsonl

PLOTS_DIR = ROOT / "plots"

ALGORITHMS = {"annoy": "Annoy", "ivfpq": "IVFPQ", "hnsw": "HNSW"}
COLORS = {"annoy": "#257de0", "ivfpq": "#f47230", "hnsw": "#00b894"}
# Light to dark, for lines ordered by the value of a build parameter.
ORDERED_COLORS = ("#84b9f3", "#519ced", "#257de0", "#1757ac", "#0e3d7e")

INK, SECONDARY_INK, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
STYLE = {
    "axes.axisbelow": True,
    "axes.edgecolor": AXIS,
    "axes.grid": True,
    "axes.labelcolor": SECONDARY_INK,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.titlecolor": INK,
    "axes.titlelocation": "left",
    "axes.titlesize": 11,
    "figure.dpi": 150,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "legend.frameon": False,
    "legend.labelcolor": SECONDARY_INK,
    "lines.linewidth": 2,
    "text.color": INK,
    "xtick.color": SECONDARY_INK,
    "ytick.color": SECONDARY_INK,
}

type Record = dict[str, Any]


def load_results(name: str) -> list[Record]:
    return list(read_jsonl(RESULTS_DIR / f"{name}_results.jsonl"))


def pareto_front(records: Sequence[Record]) -> list[Record]:
    """Records for which no other one is both faster and more precise, by falling QPS."""
    front: list[Record] = []
    best_precision = -1.0
    for record in sorted(records, key=lambda r: (-r["QPS"], -r["Precision@10"])):
        if record["Precision@10"] > best_precision:
            front.append(record)
            best_precision = record["Precision@10"]
    return front


def _plain_number(value: float, _position: int) -> str:
    return f"{value:g}" if value < 10_000 else f"{value / 1000:g}K"


def _log_qps_axis(ax: Axes) -> None:
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(_plain_number))
    ax.yaxis.set_minor_formatter(NullFormatter())


def plot_comparison() -> None:
    """Precision@10 against QPS: all configurations and the Pareto front of each algorithm."""
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    for name, label in ALGORITHMS.items():
        records = load_results(name)
        ax.scatter(
            [r["Precision@10"] for r in records],
            [r["QPS"] for r in records],
            s=14,
            color=COLORS[name],
            alpha=0.3,
            linewidths=0,
        )
        front = pareto_front(records)
        ax.plot(
            [r["Precision@10"] for r in front],
            [r["QPS"] for r in front],
            color=COLORS[name],
            marker="o",
            markersize=6,
            markeredgecolor="white",
            label=label,
        )
    _log_qps_axis(ax)
    ax.set_xlabel("Precision@10")
    ax.set_ylabel("QPS, один поток (логарифмическая шкала)")
    ax.set_title("Точность и скорость: линия — лучшие конфигурации, точки — все")
    ax.legend()
    fig.savefig(PLOTS_DIR / "comparison.png")
    plt.close(fig)


def plot_parameters(
    name: str, *, search_param: str, line_param: str, facet_param: str | None = None
) -> None:
    """Precision@10 and QPS against the search parameter, a line per build parameter value."""
    records = load_results(name)
    facets = sorted({r[facet_param] for r in records}) if facet_param else [None]
    line_values = sorted({r[line_param] for r in records})
    search_values = sorted({r[search_param] for r in records})

    fig, axes = plt.subplots(
        2,
        len(facets),
        figsize=(max(6.0, 3.2 * len(facets)), 6),
        sharex=True,
        sharey="row",
        squeeze=False,
        layout="constrained",
    )
    metrics: list[tuple[str, Callable[[Axes], None] | None]] = [
        ("Precision@10", None),
        ("QPS", _log_qps_axis),
    ]
    for row, (metric, setup) in enumerate(metrics):
        for column, facet in enumerate(facets):
            ax = axes[row, column]
            for value, color in zip(line_values, ORDERED_COLORS, strict=True):
                line = sorted(
                    (
                        r
                        for r in records
                        if r[line_param] == value and (facet is None or r[facet_param] == facet)
                    ),
                    key=lambda r: r[search_param],
                )
                ax.plot(
                    [r[search_param] for r in line],
                    [r[metric] for r in line],
                    color=color,
                    marker="o",
                    markersize=5,
                    markeredgecolor="white",
                    label=str(value),
                )
            ax.set_xscale("log")
            ax.set_xticks(search_values, [str(v) for v in search_values])
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.minorticks_off()
            if setup:
                setup(ax)
            if row == 0 and facet is not None:
                ax.set_title(f"{facet_param} = {facet}")
            if row == 1:
                ax.set_xlabel(search_param)
        axes[row, 0].set_ylabel(metric)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, title=line_param, loc="outside upper right", ncols=len(line_values)
    )
    fig.savefig(PLOTS_DIR / f"{name}.png")
    plt.close(fig)


def main() -> None:
    PLOTS_DIR.mkdir(exist_ok=True)
    with mpl.rc_context(STYLE):
        plot_comparison()
        plot_parameters("annoy", search_param="search_k", line_param="n_trees")
        plot_parameters("ivfpq", search_param="nprobe", line_param="nlist", facet_param="m")
        plot_parameters(
            "hnsw", search_param="efSearch", line_param="efConstruction", facet_param="M"
        )
    print(f"Charts are in {PLOTS_DIR}")


if __name__ == "__main__":
    main()
