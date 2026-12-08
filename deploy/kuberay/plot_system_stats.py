"""Grouped boxplots: OpenFE vs fluvial over the benchmark systems, for R2 / MUE / tau.

One axis, one pair of boxes per statistic. Each box is a distribution over the
benchmark SYSTEMS -- not over the edges inside one system -- and a grey line
joins each system's two points so the pairing stays visible.

Every statistic comes from cinnabar.stats.bootstrap_statistic, the same code
cinnabar's own plots call, so these numbers are not a reimplementation.

Two levels are supported and the level is read off the OpenFE CSV, never passed
as a flag, so "which file" and "which level" cannot disagree:

  per-edge ddG      both methods scored on edge ddG against experiment. Fluvial
                    plans its own network with lomap/kartograf, so its edges are
                    NOT OpenFE's edges; only the comparison to experiment is
                    shared.
  post-MLE dG       per-ligand dG. cinnabar's MLE fixes these only up to an
                    additive constant per network, so ours is re-centred on the
                    experimental mean, which is where OpenFE's published dG
                    already sits.

OpenFE's side is its published IndustryBenchmarks2024 run (3 x 5 ns). The
fluvial side is this campaign's CinnabarAnalyzer output. Experimental values
come from the per-ligand r_exp_dg shipped in the benchmark's own ligand SDFs,
so both methods are scored against the same measurements.

Usage:
  plot_system_stats.py <bench_ligands.json> <openfe.csv> [fluvial_dir] [out.png]

The OpenFE CSV decides what is scored: pass combined_pymbar3_calculated_dg_data.csv
for post-MLE per-ligand dG, or combined_pymbar3_edge_data.csv for per-edge ddG.
"""

import importlib
import importlib.abc
import importlib.util
import csv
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

from cinnabar.stats import bootstrap_statistic

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("stats")

plt.rcParams.update({"font.size": 13, "axes.labelsize": 13,
                     "xtick.labelsize": 13, "ytick.labelsize": 12})

# slots 1 and 2 of the validated categorical theme; validator passes all checks
OPENFE = "#2a78d6"
FLUVIAL = "#eb6834"
INK = "#1A1A1A"
MUTED = "#6B6B6B"
GRID = "#D9D9D9"

OPENFE_LABEL = "OpenFE  3 x 5 ns"
FLUVIAL_LABEL = "Fluvial  3 x 5 ns"

# our target name -> (benchmark system group, benchmark system name)
SYSTEMS = {
    "p38": ("jacs_set", "p38"), "bace": ("jacs_set", "bace"),
    "mcl1": ("jacs_set", "mcl1"), "tyk2": ("jacs_set", "tyk2"),
    "tnks2": ("merck", "tnks2"),
    "syk": ("merck", "syk"), "cmet": ("merck", "cmet"), "hif2a": ("merck", "hif2a"),
}

# Upper case by default -- these names are acronyms (TYK2, BACE, MCL1). The
# two exceptions are not: p38 is a molecular weight and the c in c-Met is a
# prefix, so upper-casing them would be wrong rather than merely loud.
LABELS = {"p38": "p38", "cmet": "cMET"}

# One colour per system, assigned in SYSTEMS order, so a system keeps its colour
# no matter which other systems have finished -- colour follows the entity, never
# its rank in whatever subset happened to be drawn. pfkfb3 was dropped with its
# colour and not just its key, so every system after it keeps the colour it was
# already published with.
#
# Eight categories is past what hue alone can carry: deuteranopia and protanopia
# collapse the red-green axis, so the hues were searched over lightness as well
# and scored on realised sRGB. Measured minimum OKLab separation (x100) over all
# 28 pairs: normal 16.9 (floor 15, passes), deuteranopia 6.2, protanopia 7.2,
# tritanopia 7.8 -- the 6-8 band, which is legal only alongside a second channel.
# Here that channel is the legend and the connector pairing each system's two
# points. The markers are all circles, so shape carries nothing.
SYSTEM_COLOURS = dict(zip(SYSTEMS, [
    "#e04172", "#f48647", "#92ac00", "#00894d", "#00b1e1",
    "#454990", "#893cde", "#980063",
]))

# A box reports order statistics, which exist for any n -- unlike a KDE, which
# interpolates density that was never measured. So the bar is lower than it was
# for violins, but not absent: below this many systems the quartiles are decided
# by one or two points and the box implies a spread it cannot support. That side
# gets its markers only.
MIN_BOX = 4

# seaborn splits `width` between the hue levels, so a category's dodge centres
# are a function of it. stripplot takes no width and always dodges on seaborn's
# default 0.8, and the marker positions are read off a stripplot -- so the boxes
# have to be drawn at 0.8 too, or every marker lands beside its own box instead
# of on it. `gap` is safe to vary: it shrinks an artist inside its slot without
# moving the slot.
DODGE_WIDTH = 0.8

# (row label, cinnabar statistic key, higher-is-better)
ROWS = [("$R^2$", "R2", True),
        ("MUE (kcal mol$^{-1}$)", "MUE", False),
        (r"Kendall $\tau$", "KTAU", True)]


def openfe_edges(csv_path: Path, group: str, name: str):
    calc, exp = [], []
    for row in csv.DictReader(open(csv_path)):
        if row["system group"] != group or row["system name"] != name:
            continue
        try:
            c = float(row["DDG_bind (kcal/mol)"]); e = float(row["exp DDG (kcal/mol)"])
        except ValueError:
            continue
        calc.append(c); exp.append(e)
    return np.array(exp), np.array(calc)


class _FluvialAlias(importlib.abc.MetaPathFinder):
    """Resolve 'fluvial.*' to this checkout's 'openplaceholder.*'.

    gufe records the writing module's import path inside the JSON, and the Iris
    campaign runs the package under its newer name. Aliasing at import time
    keeps a renamed remote readable without touching either package.
    """

    def find_spec(self, name, path=None, target=None):
        if name != "fluvial" and not name.startswith("fluvial."):
            return None
        real = "openplaceholder" + name[len("fluvial"):]
        sys.modules[name] = importlib.import_module(real)
        return importlib.util.find_spec(real)


def openfe_dg(csv_path: Path, group: str, name: str):
    """OpenFE's published post-MLE per-ligand dG for one system."""
    calc, exp = [], []
    for row in csv.DictReader(open(csv_path)):
        if row["system group"] != group or row["system name"] != name:
            continue
        try:
            c = float(row["DG (kcal/mol)"]); e = float(row["Exp DG (kcal/mol)"])
        except ValueError:
            continue
        calc.append(c); exp.append(e)
    return np.array(exp), np.array(calc)


def fluvial_dg(analysis_path: Path, exp_dg: dict[str, float]):
    """Our post-MLE per-ligand dG, shifted onto experiment's scale.

    cinnabar's MLE fixes the free energies only up to one additive constant per
    network -- `generate_absolute_values` centres them on zero. OpenFE's
    published dG is centred on the experimental mean instead, so ours is shifted
    the same way before the two are compared. Without this the ordering
    statistics would still agree but MUE would be the arbitrary offset.
    """
    analysis = _load_analysis(analysis_path)
    from openff.units import unit

    calc, exp = [], []
    for record in analysis._dg:
        name, dg = record[0], record[1]
        if name not in exp_dg:
            log.warning("  no experimental dG for %s", name)
            continue
        calc.append(dg.to(unit.kilocalorie_per_mole).m)
        exp.append(exp_dg[name])
    calc, exp = np.array(calc), np.array(exp)
    if len(calc):
        calc = calc - calc.mean() + exp.mean()
    return exp, calc


def _load_analysis(analysis_path: Path):
    if not any(isinstance(f, _FluvialAlias) for f in sys.meta_path):
        sys.meta_path.insert(0, _FluvialAlias())
    from openplaceholder.core.analysis.analyzer import AnalysisResults

    return AnalysisResults.from_json(analysis_path)


def fluvial_edges(analysis_path: Path, exp_dg: dict[str, float]):
    analysis = _load_analysis(analysis_path)
    from openff.units import unit

    calc, exp = [], []
    for lig_a, lig_b, ddg, _unc in analysis._ddg:
        if lig_a not in exp_dg or lig_b not in exp_dg:
            log.warning("  no experimental dG for %s or %s", lig_a, lig_b)
            continue
        calc.append(ddg.to(unit.kilocalorie_per_mole).m)
        exp.append(exp_dg[lig_b] - exp_dg[lig_a])
    return np.array(exp), np.array(calc)


def stat(exp, calc, key):
    """cinnabar's own bootstrap statistic; None when there is too little to fit."""
    if len(exp) < 3:
        return None
    result = bootstrap_statistic(exp, calc, statistic=key, nbootstrap=1000)
    return result["mle"], result["low"], result["high"]


def spoof(openfe_stat, key: str, rng) -> tuple[float, float, float] | None:
    """A stand-in bar for a system whose run has not finished.

    Anchored on OpenFE's own value for that system so the preview has the right
    shape, then degraded the way mcl1's real 13-edge result is degraded (R2 and
    tau a little lower, MUE a little higher) and given a wider interval, since
    our networks are smaller. It is a drawing, not a measurement, and the figure
    says so on its face.
    """
    if openfe_stat is None:
        return None
    mle = openfe_stat[0]
    if key == "MUE":
        value = mle * rng.uniform(1.05, 1.40)
    else:
        value = max(mle * rng.uniform(0.55, 1.05), 0.01)
    spread = (openfe_stat[2] - openfe_stat[1]) * rng.uniform(1.3, 2.1) / 2
    return value, max(value - spread, 0.0), value + spread


def main() -> int:
    argv = [a for a in sys.argv[1:] if a != "--spoof"]
    spoofing = "--spoof" in sys.argv
    bench = json.load(open(argv[0]))
    csv_path = Path(argv[1])
    fluvial_dir = Path(argv[2]) if len(argv) > 2 and argv[2] != "-" else None
    out = Path(argv[3]) if len(argv) > 3 else Path("system_stats.png")
    rng = np.random.default_rng(20261126)

    # The level is read off the file rather than taken as a flag, so a mismatch
    # between "which CSV" and "which level" cannot happen.
    header = next(csv.reader(open(csv_path)))
    post_mle = "DG (kcal/mol)" in header
    if not post_mle and "DDG_bind (kcal/mol)" not in header:
        log.error("%s is neither an edge nor a calculated-dG table", csv_path)
        return 1
    level = "post-MLE per-ligand dG" if post_mle else "per-edge ddG"
    log.info("scoring on %s", level)

    names = [n for n in SYSTEMS if n in bench]
    results: dict[str, dict] = {}
    for name in names:
        group, bench_name = SYSTEMS[name]
        exp, calc = (openfe_dg if post_mle else openfe_edges)(csv_path, group, bench_name)
        entry = {"openfe": {k: stat(exp, calc, k) for _, k, _ in ROWS}, "n_openfe": len(exp)}

        analysis = fluvial_dir / name / "analysis.json" if fluvial_dir else None
        if analysis and analysis.is_file():
            fexp, fcalc = (fluvial_dg if post_mle else fluvial_edges)(analysis, bench[name]["exp_dg"])
            entry["fluvial"] = {k: stat(fexp, fcalc, k) for _, k, _ in ROWS}
            entry["n_fluvial"] = len(fexp)
        elif spoofing:
            entry["fluvial"] = {k: spoof(entry["openfe"][k], k, rng) for _, k, _ in ROWS}
            entry["n_fluvial"] = 0
            entry["spoofed"] = True
        else:
            entry["fluvial"] = {k: None for _, k, _ in ROWS}
            entry["n_fluvial"] = 0
        results[name] = entry
        note = ""
        if post_mle and entry["n_fluvial"]:
            # OpenFE's own get_statistics.py skips a dataset below these, citing
            # Hahn et al. (doi 10.33011/livecoms.4.1.1497). Reported rather than
            # enforced: our networks are smaller by construction, and dropping
            # them silently would hide that.
            span = float(fexp.max() - fexp.min())
            if len(fexp) < 16 or span < 3.0:
                note = f"  UNDERPOWERED n={len(fexp)} range={span:.1f} kcal/mol"
        log.info("%-8s openfe n=%-3d fluvial n=%-3d%s%s", name, entry["n_openfe"],
                 entry["n_fluvial"], "  SPOOFED" if entry.get("spoofed") else "", note)

    # One axis, one pair of boxes per statistic: the left box is OpenFE's
    # distribution ACROSS SYSTEMS, the right box is ours. The population being
    # drawn is the benchmark systems, not the edges inside one of them.
    # R2 and Kendall tau are dimensionless and MUE is in kcal/mol; all three sit
    # in roughly the same numeric range, so they share one scale and the unit is
    # named on the category rather than on the axis.
    rows = []
    for name in names:
        for series, method in (("openfe", OPENFE_LABEL), ("fluvial", FLUVIAL_LABEL)):
            for label, key, _ in ROWS:
                value = results[name][series][key]
                if value is None:
                    continue
                rows.append({"statistic": label, "value": value[0], "method": method,
                             "system": name,
                             "placeholder": series == "fluvial" and bool(results[name].get("spoofed"))})
    frame = pd.DataFrame(rows)
    # fixed categories so the hue order (and therefore which side of each pair
    # a method gets) does not depend on which systems happen to have finished
    frame["statistic"] = pd.Categorical(frame["statistic"], [label for label, _, _ in ROWS])
    frame["method"] = pd.Categorical(frame["method"], [OPENFE_LABEL, FLUVIAL_LABEL])

    fig, ax = plt.subplots(figsize=(10.5, 6.4), dpi=200)
    palette = {OPENFE_LABEL: OPENFE, FLUVIAL_LABEL: FLUVIAL}
    counts = {m: frame[frame["method"] == m]["system"].nunique()
              for m in (OPENFE_LABEL, FLUVIAL_LABEL)}
    thin = [m for m, n in counts.items() if n < MIN_BOX]
    # Dropping a method's rows from the boxes only. The strips below still get
    # the whole frame, so the dodged positions -- and therefore the connectors --
    # are unaffected by which side happens to have a box.
    for method in thin:
        log.info("no box for %s: %d systems is below MIN_BOX=%d, markers only",
                 method, counts[method], MIN_BOX)
    boxes = frame[~frame["method"].isin(thin)]
    if not boxes.empty:
        # showfliers off: every system is drawn individually below, so a flier
        # would be the same point twice, once in a colour that means something
        # and once in a colour that does not.
        sns.boxplot(data=boxes, x="statistic", y="value", hue="method",
                    palette=palette, width=DODGE_WIDTH, gap=0.12, linewidth=1.1,
                    linecolor=MUTED, showfliers=False, ax=ax)
        # alpha is set on the drawn patches rather than passed in: the boxes are
        # the first artists on the axis, so these are exactly them.
        for patch in ax.patches:
            patch.set_alpha(0.45)
    # n is small enough that the box alone would oversell itself, so
    # every system is drawn too. The markers are coloured by SYSTEM, so method is
    # carried by the dodge -- which half of the category a marker sits on.
    #
    # One throwaway stripplot runs purely to learn where seaborn's dodge lands.
    # A hardcoded +-0.2 would drift silently if seaborn's width or gap defaults
    # changed, and the only symptom would be connectors that miss their markers.
    # OpenFE is the first hue level, so it takes the half left of the centre.
    drawn = {id(c) for c in ax.collections}
    sns.stripplot(data=frame, x="statistic", y="value", hue="method", dodge=True,
                  palette=palette, size=7, jitter=0, legend=False, ax=ax)
    centres: dict[tuple[int, str], float] = {}
    probe = [c for c in ax.collections if id(c) not in drawn]
    for collection in probe:
        for x, _ in collection.get_offsets():
            position = int(round(x))
            centres[(position, OPENFE_LABEL if x < position else FLUVIAL_LABEL)] = x
        collection.remove()

    # jitter stays off: the connectors have to land ON the markers, and a random
    # x would make every line cross its neighbours at a random angle, which is
    # the one thing a paired plot must not do.
    for name in names:
        colour = SYSTEM_COLOURS[name]
        for series, method in (("openfe", OPENFE_LABEL), ("fluvial", FLUVIAL_LABEL)):
            # a hollow marker is a placeholder, not a result
            hollow = series == "fluvial" and bool(results[name].get("spoofed"))
            xs, ys = [], []
            for position, (_, key, _) in enumerate(ROWS):
                value = results[name][series][key]
                x = centres.get((position, method))
                if value is None or x is None:
                    continue
                xs.append(x)
                ys.append(value[0])
            if not xs:
                continue
            ax.scatter(xs, ys, marker="o", s=58,
                       facecolor="white" if hollow else colour,
                       edgecolor=colour if hollow else "white",
                       linewidth=1.6 if hollow else 1.4, zorder=5)

    # One connector per system per statistic. The two boxes show the two
    # distributions; they cannot show WHICH system moved where, and a given
    # shift in quartiles is equally consistent with every system moving a little
    # or one moving a lot. Recessive grey: a reading aid, not a measurement.
    for name in names:
        for position, (_, key, _) in enumerate(ROWS):
            a, b = results[name]["openfe"][key], results[name]["fluvial"][key]
            if a is None or b is None:
                continue
            x_a, x_b = centres.get((position, OPENFE_LABEL)), centres.get((position, FLUVIAL_LABEL))
            if x_a is None or x_b is None:
                continue
            ax.plot([x_a, x_b], [a[0], b[0]], color=MUTED, lw=1.0, alpha=0.55,
                    zorder=4, solid_capstyle="round",
                    ls=":" if results[name].get("spoofed") else "-")

    ax.set_xlabel("")
    ax.set_ylabel("Performance (absolute)", color=INK)
    ax.grid(True, axis="y", color=GRID, lw=0.6, alpha=0.7)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.tick_params(colors=MUTED)
    ax.set_xticks(range(len(ROWS)))
    ax.set_xticklabels([label for label, _, _ in ROWS], color=INK)

    # Built rather than scraped off the axis: a method with too few systems has
    # no box to scrape, and its key should show the marker that IS drawn.
    handles, labels = [], []
    for method, colour in ((OPENFE_LABEL, OPENFE), (FLUVIAL_LABEL, FLUVIAL)):
        handles.append(
            plt.Line2D([], [], ls="none", marker="o", ms=7, mfc=MUTED, mec="white", mew=1.2)
            if method in thin
            else matplotlib.patches.Patch(facecolor=colour, alpha=0.45, edgecolor="none"))
        labels.append(method + ("  (markers only)" if method in thin else ""))
    spoofed = any(r.get("spoofed") for r in results.values())
    if spoofed:
        handles.append(plt.Line2D([], [], ls="none", marker="o", ms=7,
                                  mfc="white", mec=MUTED, mew=1.6))
        labels.append("placeholder, not measured")
    method_legend = ax.legend(handles, labels, frameon=False, ncol=len(handles),
                              loc="lower left", fontsize=11, bbox_to_anchor=(0.0, 1.01))
    ax.add_artist(method_legend)

    # The dots carry system identity in colour, so the system key is the one
    # that must be present -- and under the axis, where the per-statistic notes
    # used to sit. Eight dichromat-floor hues are not self-identifying; this
    # legend is the channel that makes them readable.
    system_legend = ax.legend(
              [plt.Line2D([], [], ls="none", marker="o", ms=7, mfc=SYSTEM_COLOURS[n],
                          mec="white", mew=1.2) for n in names],
              [LABELS.get(n, n.upper()) for n in names],
              frameon=False, ncol=len(names), loc="upper center",
              bbox_to_anchor=(0.5, -0.045), fontsize=10,
              columnspacing=0.9, handletextpad=0.25)
    if spoofed:
        fig.text(0.5, 0.5, "PLACEHOLDER\nNOT DATA", transform=fig.transFigure,
                 fontsize=72, color=FLUVIAL, alpha=0.13, ha="center", va="center",
                 rotation=24, weight="bold", zorder=10)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight", pad_inches=0.18,
                bbox_extra_artists=(method_legend, system_legend))
    log.info("wrote %s", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
