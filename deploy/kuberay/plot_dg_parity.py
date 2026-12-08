"""Cinnabar-style parity panels: Fluvial against OpenFE on absolute per-ligand dG.

One square panel per benchmark system, each a method-vs-method scatter. Both
axes are predictions -- this is not a validation against experiment -- so
cinnabar will not draw it; the panels follow its conventions by hand.

Only ligands both methods scored appear. Fluvial plans its own network with
lomap/kartograf, so its edges are not OpenFE's edges, but the MLE runs over
ligands and the ligand sets do overlap.

THE ADDITIVE CONSTANT. cinnabar's MLE fixes a network's free energies only up
to one additive constant, so an absolute dG is meaningless until something
pins it. Each side is pinned the same way: shifted so its mean over the SHARED
ligands equals the experimental mean over those same ligands. That is what
OpenFE's published dG already does for its own full set, and re-doing it on
the shared subset keeps the two sides symmetric. The consequence is on the
face of the plot: the cloud's centroid sits on the diagonal by construction,
so a panel shows scatter and ordering, never a systematic offset. MUE and RMSE
below are therefore post-centring; R2 does not depend on the centring at all.

Usage: plot_dg_parity.py <openfe_calculated_dg.csv> <fluvial_dir> [out.png]
"""

import csv
import logging
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Imported rather than restated so a system cannot be drawn in one colour here
# and another in the stats figure: colour follows the entity, and there is only
# one place that mapping lives.
from plot_system_stats import (GRID, INK, LABELS, MUTED, SYSTEM_COLOURS,
                               SYSTEMS, _load_analysis)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("dg-parity")

plt.rcParams.update({"font.size": 12, "axes.labelsize": 14,
                     "xtick.labelsize": 11, "ytick.labelsize": 11})

BAND = "#000000"
PAD = 0.6


def openfe_rows(csv_path: Path, group: str, name: str) -> dict[str, tuple[float, float, float]]:
    """ligand -> (calculated dG, its uncertainty, experimental dG), one system."""
    rows = {}
    for row in csv.DictReader(open(csv_path)):
        if row["system group"] != group or row["system name"] != name:
            continue
        try:
            dg = float(row["DG (kcal/mol)"])
            unc = float(row["uncertainty (kcal/mol)"])
            exp = float(row["Exp DG (kcal/mol)"])
        except ValueError:
            continue
        rows[row["ligand name"]] = (dg, unc, exp)
    return rows


def fluvial_rows(analysis_path: Path) -> dict[str, tuple[float, float]]:
    """ligand -> (calculated dG, its uncertainty), from our CinnabarAnalyzer output."""
    analysis = _load_analysis(analysis_path)
    from openff.units import unit

    return {name: (dg.to(unit.kilocalorie_per_mole).m,
                   unc.to(unit.kilocalorie_per_mole).m)
            for name, dg, unc in analysis._dg}


def panel_data(csv_path: Path, analysis_path: Path, name: str):
    group, bench_name = SYSTEMS[name]
    theirs = openfe_rows(csv_path, group, bench_name)
    ours = fluvial_rows(analysis_path)
    shared = sorted(set(theirs) & set(ours))
    for ligand in sorted(set(ours) - set(theirs)):
        log.warning("  %s: %s has no published OpenFE dG", name, ligand)
    if len(shared) < 3:
        log.warning("  %s: only %d shared ligands, skipping", name, len(shared))
        return None

    exp = np.array([theirs[l][2] for l in shared])
    x = np.array([theirs[l][0] for l in shared])
    y = np.array([ours[l][0] for l in shared])
    x = x - x.mean() + exp.mean()
    y = y - y.mean() + exp.mean()
    xerr = np.array([theirs[l][1] for l in shared])
    yerr = np.array([ours[l][1] for l in shared])

    diff = y - x
    stats = {"n": len(shared),
             "mue": float(np.abs(diff).mean()),
             "rmse": float(np.sqrt((diff ** 2).mean())),
             "r2": float(np.corrcoef(x, y)[0, 1] ** 2)}
    return x, y, xerr, yerr, stats


def grid_shape(n: int) -> tuple[int, int]:
    ncols = 1 if n == 1 else 2 if n <= 4 else 3 if n <= 6 else 4
    return -(-n // ncols), ncols


def draw(ax, name, x, y, xerr, yerr, stats):
    lo = min((x - xerr).min(), (y - yerr).min()) - PAD
    hi = max((x + xerr).max(), (y + yerr).max()) + PAD
    span = [lo, hi]

    # 0.5 and 1.0 kcal/mol bands, drawn before the marks so they stay recessive
    for width, alpha in ((1.0, 0.07), (0.5, 0.07)):
        ax.fill_between(span, [s - width for s in span], [s + width for s in span],
                        color=BAND, alpha=alpha, lw=0)
    ax.plot(span, span, ls=":", lw=1.8, color=MUTED, zorder=1)

    colour = SYSTEM_COLOURS[name]
    ax.errorbar(x, y, xerr=xerr, yerr=yerr, fmt="o", ms=7, mfc=colour,
                mec="white", mew=1.2, ecolor=MUTED, elinewidth=1.1,
                capsize=0, zorder=3)

    ax.set_xlim(*span)
    ax.set_ylim(*span)
    ax.set_aspect("equal")
    ax.xaxis.set_major_locator(plt.MaxNLocator(4))
    ax.yaxis.set_major_locator(plt.MaxNLocator(4))
    ax.grid(True, color=GRID, lw=0.6, alpha=0.6)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.tick_params(colors=MUTED)
    # One series per panel, so the title names it and no legend is needed. The
    # title is ink, not the series colour -- a swatch beside it carries identity
    # so that the text stays readable as text.
    ax.set_title(LABELS.get(name, name.upper()), color=INK, fontsize=13,
                 fontweight="bold", loc="left", x=0.058, pad=9)
    ax.scatter([0.0], [1.045], s=70, marker="o", facecolor=colour,
               edgecolor="white", linewidth=1.2, transform=ax.transAxes,
               clip_on=False, zorder=6)
    ax.text(0.04, 0.96, "N = {n}\nMUE = {mue:.2f}\n$R^2$ = {r2:.2f}".format(**stats),
            transform=ax.transAxes, va="top", ha="left", fontsize=10,
            color=MUTED, linespacing=1.5)


def main() -> int:
    if len(sys.argv) < 3:
        log.error(__doc__.strip().splitlines()[-1])
        return 1
    csv_path = Path(sys.argv[1])
    fluvial_dir = Path(sys.argv[2])
    out = Path(sys.argv[3]) if len(sys.argv) > 3 else Path("dg_parity.png")

    panels = []
    for name in SYSTEMS:
        analysis = fluvial_dir / name / "analysis.json"
        if not analysis.is_file():
            log.info("%-8s no analysis.json yet, no panel", name)
            continue
        data = panel_data(csv_path, analysis, name)
        if data is None:
            continue
        panels.append((name, *data))
        s = data[4]
        log.info("%-8s n=%-3d MUE=%.2f RMSE=%.2f R2=%.2f",
                 name, s["n"], s["mue"], s["rmse"], s["r2"])

    if not panels:
        log.error("no system has both a published OpenFE dG and an analysis.json")
        return 1

    nrows, ncols = grid_shape(len(panels))
    # Square slots: every panel is equal-aspect, so a slot taller than it is
    # wide would be padded with whitespace rather than filled with axes.
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.5 * ncols, 3.5 * nrows),
                             dpi=200, squeeze=False, layout="constrained")
    flat = axes.ravel()
    for ax, (name, x, y, xerr, yerr, stats) in zip(flat, panels):
        draw(ax, name, x, y, xerr, yerr, stats)
    for ax in flat[len(panels):]:
        ax.set_visible(False)

    fig.supxlabel("OpenFE $\\Delta$G (kcal mol$^{-1}$)  -  3 x 5 ns", color=INK)
    fig.supylabel("Fluvial $\\Delta$G (kcal mol$^{-1}$)  -  3 x 5 ns", color=INK)
    fig.savefig(out)
    log.info("wrote %s", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
