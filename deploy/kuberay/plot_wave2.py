"""Plot wave-2 TYK2 ddG: fluvial prediction against experiment, via cinnabar.

Experimental affinities are Ki from the primary literature as curated by
OpenFE's protein-ligand-benchmark (data/tyk2/00_data/ligands.yml), converted
here with dG = RT ln(Ki) at 298.15 K rather than stored pre-converted, so the
conversion is auditable.

ejm_44 is the one exception: it has no Ki in that file. Its dG is derived from
the experimental ddG of edge ejm_31 -> ejm_44 (+2.12 kcal/mol) reported in
IndustryBenchmarks2024, which puts it at -7.45 kcal/mol, i.e. Ki 3.44 uM. That
is the weakest ligand of the seven and consistent with the t-butyl sterics, but
it is a derived number and is marked as such below.
"""

import logging
import math
import sys
from pathlib import Path

from openff.units import unit

from cinnabar import FEMap
from cinnabar import plotting as cinnabar_plotting
from gufe.tokenization import GufeKey
from openplaceholder.core.io import DataRef, get_gufe_data
from openplaceholder.core.simulation.simulator import SimulationResults
from openplaceholder.impl.analyzers import CinnabarAnalyzer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("plot")

RT = 0.001987204258640832 * 298.15  # kcal/mol

# Ki in molar, from protein-ligand-benchmark; doi 10.1016/j.ejmech.2013.03.070
# except jmc_27 (10.1021/jm400266t).
KI = {
    # the full TYK2 set that has a measured Ki, so this script works for any
    # edge subset as results arrive
    "jmc_23": 2.500e-9,
    "ejm_46": 0.005e-6,
    "jmc_27": 5.100e-9,
    "jmc_28": 8.500e-9,
    "ejm_54": 0.018e-6,
    "ejm_42": 0.064e-6,
    "ejm_47": 0.074e-6,
    "ejm_45": 0.094e-6,
    "ejm_31": 0.096e-6,
    "ejm_55": 0.170e-6,
    "ejm_48": 0.240e-6,
    "ejm_50": 0.250e-6,
    "ejm_43": 0.840e-6,
}
# dG derived from a benchmark experimental ddG, not from a measured Ki.
DERIVED_DG = {"ejm_44": -7.45}
EXPT_UNCERTAINTY = 0.18  # kcal/mol, propagated from the reported Ki errors



def experimental_dg() -> dict[str, float]:
    values = {name: RT * math.log(ki) for name, ki in KI.items()}
    values.update(DERIVED_DG)
    return values


def main() -> int:
    results_uri = Path(sys.argv[1] if len(sys.argv) > 1 else "sim_results.json").resolve()
    if not results_uri.exists():
        log.error("no simulation results at %s", results_uri)
        return 1
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("tyk2_wave2_ddg.png")

    # Accept either the merged sim_results.json (written once, at the end of
    # simulate_network) or a transform_cache directory, which gains one file per
    # leg as it finishes -- the latter is what makes this refreshable mid-run.
    def load(path: Path) -> SimulationResults | None:
        ref: DataRef[SimulationResults] = DataRef(path.as_uri(), GufeKey(""), SimulationResults)
        return get_gufe_data(ref)

    if results_uri.is_dir():
        parts = []
        for leg_file in sorted(results_uri.iterdir()):
            if not leg_file.is_file():
                continue
            part = load(leg_file)
            if part is not None:
                parts.append(part)
        if not parts:
            log.error("no readable leg results in %s", results_uri)
            return 1
        log.info("merging %d cached legs from %s", len(parts), results_uri)
        results = SimulationResults.merge(parts)
    else:
        results = load(results_uri)
    if results is None:
        log.error("could not deserialise %s", results_uri)
        return 1

    # Reuse the analyzer's own extraction so the predicted numbers are exactly
    # the ones fluvial would report, not a reimplementation.
    records, discarded = CinnabarAnalyzer.extract_free_energies(results)
    if discarded:
        log.warning("analyzer discarded ligands outside the largest component: %s", sorted(discarded))
    if not records:
        log.error("no ddG records extracted")
        return 1

    expt = experimental_dg()
    femap = FEMap()

    # Only ligands that actually appear in an edge. Adding the whole table
    # inflates n_ligands and makes cinnabar compute statistics over ligands with
    # no computational data (numpy "Degrees of freedom <= 0").
    participating = {n for rec in records for n in (rec[0], rec[1])}
    expt = {k: v for k, v in expt.items() if k in participating}

    for name, dg in sorted(expt.items()):
        femap.add_experimental_measurement(
            label=name,
            value=dg * unit.kilocalorie_per_mole,
            uncertainty=EXPT_UNCERTAINTY * unit.kilocalorie_per_mole,
            source="Ki (derived)" if name in DERIVED_DG else "Ki",
        )

    plotted = 0
    for lig_a, lig_b, ddg, uncertainty in records:
        if lig_a not in expt or lig_b not in expt:
            log.warning("skipping %s -> %s: no experimental value", lig_a, lig_b)
            continue
        femap.add_relative_calculation(
            labelA=lig_a,
            labelB=lig_b,
            value=ddg.to(unit.kilocalorie_per_mole),
            uncertainty=uncertainty.to(unit.kilocalorie_per_mole),
            source="fluvial",
        )
        plotted += 1
        log.info(
            "  %-8s -> %-8s  calc %+6.2f +/- %.2f   exp %+6.2f",
            lig_a,
            lig_b,
            ddg.to(unit.kilocalorie_per_mole).m,
            uncertainty.to(unit.kilocalorie_per_mole).m,
            expt[lig_b] - expt[lig_a],
        )

    if plotted == 0:
        log.error("no edges had experimental values on both ends")
        return 1
    log.info("%d edges, %d ligands, weakly connected=%s", plotted, femap.n_ligands, femap.check_weakly_connected())

    cinnabar_plotting.plot_DDGs(
        femap,
        source="fluvial",
        method_name="fluvial (OpenFE RBFE, 1 ns)",
        target_name="TYK2",
        title="TYK2 relative binding free energies",
        filename=str(out),
    )
    log.info("wrote %s", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
