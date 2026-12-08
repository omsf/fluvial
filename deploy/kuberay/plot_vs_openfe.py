"""Scatter our predicted ddG against OpenFE's predicted ddG, edge by edge.

This is a method-vs-method parity plot, not a validation against experiment:
both axes are predictions. cinnabar only plots calculated-vs-experimental, so
this is drawn directly.

OpenFE's values are the JACS-set TYK2 edges from IndustryBenchmarks2024
(combined_pymbar3_edge_data.csv, columns DDG_bind / stdev DDG_bind), run at
3 x 5 ns against this project's 1 x 1 ns. Embedded rather than re-read from the
CSV so the plot does not depend on a scratch download.

Usage: plot_vs_openfe.py <sim_results.json | transform_cache dir> [out.png]
"""

import logging
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 15, "axes.labelsize": 15, "xtick.labelsize": 14, "ytick.labelsize": 14})
from openff.units import unit

from gufe.tokenization import GufeKey
from openplaceholder.core.io import DataRef, get_gufe_data
from openplaceholder.core.simulation.simulator import SimulationResults
from openplaceholder.impl.analyzers import CinnabarAnalyzer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("vs-openfe")

OPENFE_DDG = {
    ("ejm_31", "ejm_42"): (+0.55, 0.05),
    ("ejm_31", "ejm_44"): (+2.71, 0.26),
    ("ejm_31", "ejm_45"): (+0.27, 0.11),
    ("ejm_31", "ejm_46"): (-1.38, 0.12),
    ("ejm_31", "ejm_48"): (+0.65, 0.19),
    ("ejm_42", "ejm_54"): (-0.92, 0.11),
    ("ejm_43", "ejm_42"): (-1.96, 0.15),
    ("ejm_44", "ejm_43"): (-1.27, 0.10),
    ("ejm_47", "ejm_31"): (-0.10, 0.37),
    ("ejm_47", "ejm_50"): (+0.12, 0.21),
    ("ejm_49", "ejm_31"): (-0.84, 0.14),
    ("ejm_49", "ejm_50"): (-1.08, 0.14),
    ("ejm_50", "ejm_42"): (-0.06, 0.24),
    ("ejm_50", "ejm_48"): (+0.56, 0.15),
    ("ejm_50", "ejm_55"): (-0.82, 0.17),
    ("ejm_55", "ejm_54"): (-0.30, 0.23),
    ("jmc_23", "ejm_31"): (+1.24, 0.04),
    ("jmc_23", "jmc_27"): (-0.02, 0.14),
    ("jmc_23", "jmc_28"): (+0.76, 0.08),
    ("jmc_27", "ejm_46"): (+0.18, 0.06),
    ("jmc_28", "jmc_30"): (-1.01, 0.05),
    ("jmc_30", "ejm_46"): (+0.53, 0.12),
}

MARK = "#3F6FD8"   # single series: one hue, no legend needed
INK = "#1A1A1A"
MUTED = "#6B6B6B"
GRID = "#D9D9D9"
BAND = "#000000"


def load_results(path: Path) -> SimulationResults | None:
    def one(p: Path) -> SimulationResults | None:
        ref: DataRef[SimulationResults] = DataRef(p.as_uri(), GufeKey(""), SimulationResults)
        return get_gufe_data(ref)

    if not path.is_dir():
        return one(path)
    parts = [r for f in sorted(path.iterdir()) if f.is_file() and (r := one(f)) is not None]
    if not parts:
        return None
    log.info("merging %d cached legs from %s", len(parts), path)
    return SimulationResults.merge(parts)


def main() -> int:
    results_path = Path(sys.argv[1] if len(sys.argv) > 1 else "sim_results.json").resolve()
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("tyk2_vs_openfe.png")
    if not results_path.exists():
        log.error("no results at %s", results_path)
        return 1

    results = load_results(results_path)
    if results is None:
        log.error("could not read %s", results_path)
        return 1

    records, _ = CinnabarAnalyzer.extract_free_energies(results)
    points = []
    for lig_a, lig_b, ddg, uncertainty in records:
        ours = ddg.to(unit.kilocalorie_per_mole).m
        ours_sd = uncertainty.to(unit.kilocalorie_per_mole).m
        if (lig_a, lig_b) in OPENFE_DDG:
            theirs, theirs_sd = OPENFE_DDG[(lig_a, lig_b)]
        elif (lig_b, lig_a) in OPENFE_DDG:
            # stored in the opposite direction; a ddG flips sign, its spread does not
            theirs, theirs_sd = OPENFE_DDG[(lig_b, lig_a)]
            theirs = -theirs
        else:
            log.warning("no OpenFE value for %s -> %s", lig_a, lig_b)
            continue
        points.append((f"{lig_a}->{lig_b}", theirs, theirs_sd, ours, ours_sd))

    if not points:
        log.error("no edges in common with OpenFE's published set")
        return 1

    diffs = [p[3] - p[1] for p in points]
    rmse = math.sqrt(sum(d * d for d in diffs) / len(diffs))
    mue = sum(abs(d) for d in diffs) / len(diffs)
    log.info("%-22s %8s %8s %7s", "edge", "openfe", "ours", "diff")
    for name, theirs, _ts, ours, _os in points:
        log.info("  %-22s %+7.2f %+8.2f %+7.2f", name, theirs, ours, ours - theirs)
    log.info("N=%d  RMSE=%.2f  MUE=%.2f kcal/mol", len(points), rmse, mue)

    lo = min(min(p[1] - p[2] for p in points), min(p[3] - p[4] for p in points)) - 0.6
    hi = max(max(p[1] + p[2] for p in points), max(p[3] + p[4] for p in points)) + 0.6
    span = [lo, hi]

    fig, ax = plt.subplots(figsize=(7.2, 7.2), dpi=200)
    for width, alpha in ((1.0, 0.07), (0.5, 0.07)):
        ax.fill_between(span, [s - width for s in span], [s + width for s in span],
                        color=BAND, alpha=alpha, lw=0)
    ax.plot(span, span, ls=":", lw=2, color=MUTED, zorder=1)
    ax.axhline(0, lw=1.2, color=MUTED, alpha=0.8, zorder=2)
    ax.axvline(0, lw=1.2, color=MUTED, alpha=0.8, zorder=2)

    ax.errorbar([p[1] for p in points], [p[3] for p in points],
                xerr=[p[2] for p in points], yerr=[p[4] for p in points],
                fmt="o", ms=9, mfc=MARK, mec="white", mew=1.5,
                ecolor=MUTED, elinewidth=1.5, capsize=0, zorder=3)

    ax.set_xlim(*span)
    ax.set_ylim(*span)
    ax.xaxis.set_major_locator(plt.MaxNLocator(5))
    ax.yaxis.set_major_locator(plt.MaxNLocator(5))
    ax.set_aspect("equal")
    ax.set_xlabel("OpenFE $\\Delta\\Delta$G (kcal mol$^{-1}$)  -  3 x 5 ns", color=INK)
    ax.set_ylabel("Fluvial $\\Delta\\Delta$G (kcal mol$^{-1}$)  -  1 x 1 ns", color=INK)
    ax.grid(True, color=GRID, lw=0.6, alpha=0.6)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.tick_params(colors=MUTED)

    fig.tight_layout()
    fig.savefig(out)
    log.info("wrote %s", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
