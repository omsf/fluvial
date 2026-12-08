"""Pooled per-edge ddG error against experiment, OpenFE vs Fluvial.

Every edge from every network we have an analysis for goes into one pot,
including partially-run networks such as mcl1 -- an edge is scoreable on its
own, so a network does not have to be complete to contribute the edges that
are. One box per method; the mean of each box is that method's MUE.

Fluvial plans its own network with lomap/kartograf, so its edges are NOT
OpenFE's edges. Only the comparison to experiment is shared, and both sides
are restricted to the same systems so the pots are drawn from the same
targets.

Pass --by-system to split the same pot into one pair of boxes per system
instead of pooling every network into one.

Usage: plot_ddg_mue.py <bench_ligands.json> <openfe_edge_data.csv> <fluvial_dir> [out.png] [--by-system]
"""

import json
import logging
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from plot_system_stats import (FLUVIAL, LABELS, OPENFE, SYSTEMS, fluvial_edges,
                               openfe_edges)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("ddg-mue")

plt.rcParams.update({"font.size": 20, "axes.labelsize": 22, "axes.titlesize": 20,
                     "xtick.labelsize": 22, "ytick.labelsize": 20})


def main() -> int:
    argv = [a for a in sys.argv[1:] if a != "--by-system"]
    by_system = "--by-system" in sys.argv
    if len(argv) < 3:
        log.error(__doc__.strip().splitlines()[-1])
        return 1
    bench = json.load(open(argv[0]))
    csv_path = Path(argv[1])
    fluvial_dir = Path(argv[2])
    out = Path(argv[3]) if len(argv) > 3 else Path("ddg_mue.png")

    rows = []
    for name in SYSTEMS:
        analysis = fluvial_dir / name / "analysis.json"
        if not analysis.is_file():
            log.info("%-8s no analysis.json, contributes nothing", name)
            continue
        group, bench_name = SYSTEMS[name]
        for method, (exp, calc) in (
                ("OpenFE", openfe_edges(csv_path, group, bench_name)),
                ("Fluvial", fluvial_edges(analysis, bench[name]["exp_dg"]))):
            error = np.abs(calc - exp)
            rows += [{"method": method, "error": e, "system": name} for e in error]
            log.info("%-8s %-8s edges=%-4d MUE=%.2f", name, method, len(error),
                     error.mean() if len(error) else float("nan"))

    if not rows:
        log.error("no system has both a published OpenFE edge table and an analysis.json")
        return 1

    frame = pd.DataFrame(rows)
    # Two lines rather than one: the system list grows with the campaign, and a
    # single line would run off a 7-inch figure once there are more than a few.
    drawn = [n for n in SYSTEMS if n in set(frame["system"])]
    for method in ("OpenFE", "Fluvial"):
        sub = frame[frame["method"] == method]["error"]
        log.info("POOLED %-8s n=%-4d MUE=%.2f", method, len(sub), sub.mean())

    palette = {"OpenFE": OPENFE, "Fluvial": FLUVIAL}
    if by_system:
        # x is the system and the method moves to hue, so the two pots are the
        # same rows as the pooled figure -- only the grouping changes.
        frame["label"] = [LABELS.get(n, n.upper()) for n in frame["system"]]
        order = [LABELS.get(n, n.upper()) for n in drawn]
        fig, ax = plt.subplots(figsize=(13, 8), dpi=200)
        sns.boxplot(data=frame, x="label", y="error", hue="method",
                    palette=palette, order=order,
                    hue_order=["OpenFE", "Fluvial"], ax=ax)
        ax.legend(title="")
    else:
        fig, ax = plt.subplots(figsize=(7, 8), dpi=200)
        sns.boxplot(data=frame, x="method", y="error", hue="method",
                    palette=palette, order=["OpenFE", "Fluvial"],
                    legend=False, ax=ax)
    ax.set_title("PLB: {}\n{} edges".format(
        ", ".join(LABELS.get(n, n.upper()) for n in drawn), len(frame)))
    ax.set_xlabel("")
    ax.set_ylabel("Per-edge error vs experiment (kcal mol$^{-1}$)")
    fig.tight_layout()
    fig.savefig(out)
    log.info("wrote %s", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
