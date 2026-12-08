"""Run six specific TYK2 edges on the Ray cluster.

The edges are pinned rather than planned. They were chosen because OpenFE's own
industry-benchmark run reproduces them well (mean |calc - exp| = 0.31 kcal/mol
over the six, from IndustryBenchmarks2024 combined_pymbar3_edge_data.csv), while
staying connected: CinnabarAnalyzer keeps only the largest connected component,
so a well-agreeing but isolated edge would be silently discarded.

KartografMapper cannot express this: it hands RBFEAlchemicalNetworkPlanner only
the ligand *nodes*, so the planner re-plans a minimal spanning network of its
own. The planner does take a ligand_network_planner callable, which is the hook
used here, so nothing in the library changes.
"""

import copy
import logging
import os
from pathlib import Path

import openfe
from openfe.setup.alchemical_network_planner import RBFEAlchemicalNetworkPlanner
from openff.units import unit

from openplaceholder.core.io import DataRef, FSDataRefIO, get_gufe_data
from openplaceholder.core.loader import load_toml
from openplaceholder.core.orchestration.flow import run_prefect_ray
from openplaceholder.core.pipeline import Pipeline, Stage
from openplaceholder.core.structure import StructureSeries, StructureSet
from openplaceholder.impl.mappers import KartografMapper

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("wave2")

CONFIG = Path(os.environ.get("OPH_CONFIG", "/opt/tyk2_wave2.toml"))

# (ligand_a, ligand_b, OpenFE |calc-exp|, experimental ddG) -- the last two are
# recorded only so the selection is auditable from the run log.
EDGES = [
    ("ejm_31", "ejm_48", 0.11, 0.54),
    ("ejm_50", "ejm_48", 0.58, -0.02),
    ("ejm_47", "ejm_31", 0.26, 0.16),
    ("ejm_31", "ejm_45", 0.29, -0.02),
    ("ejm_31", "ejm_46", 0.39, -1.77),
    ("ejm_31", "ejm_44", 0.59, 2.12),
]

# Generation is batched at <=4 queries. OpenFold-3 re-runs trainer.predict for
# any query whose structures are incomplete, and lightning calls prepare_data
# again on that second pass; preprocess_colabfold_msas raises FileExistsError if
# msas/raw already exists, which it does by then because cleanup only runs at the
# end of a successful run. Four queries completed in one pass on 2026-11-11;
# seven did not. Separate generator_directory per batch so a crashed batch
# cannot poison the next one.
BATCHES = {
    "a": ["ejm_31", "ejm_44", "ejm_45", "ejm_46"],
    "b": ["ejm_47", "ejm_48", "ejm_50"],
}


def build_pinned_network(structures: StructureSeries) -> openfe.AlchemicalNetwork:
    names = [(a, b) for a, b, _, _ in EDGES]

    ligands = []
    for structure in structures.iter_series():
        mol = structure.to_rdkit_ligand_mol()
        ligands.append(openfe.SmallMoleculeComponent(mol, name=structure.ligand_name))
    present = {lig.name for lig in ligands}
    missing = {n for pair in names for n in pair} - present
    if missing:
        raise RuntimeError(f"pinned edges need ligands that selection did not yield: {sorted(missing)}")

    def pinned(ligands, mappers, scorer):  # signature fixed by the planner
        _ = scorer
        return openfe.ligand_network_planning.generate_network_from_names(
            ligands=list(ligands), mapper=list(mappers)[0], names=names
        )

    planner = RBFEAlchemicalNetworkPlanner(
        mappers=[openfe.setup.KartografAtomMapper()],
        ligand_network_planner=pinned,
    )
    return planner(
        ligands=ligands,
        solvent=openfe.SolventComponent(
            ion_concentration=0.15 * unit.molar,
            positive_ion="Na",
            negative_ion="Cl",
            neutralize=True,
        ),
        # reused rather than reimplemented so the protein is prepared exactly as
        # the normal mapping stage would prepare it
        protein=KartografMapper._extract_protein(structures.series[0]),
    )


def main() -> None:
    config = load_toml(CONFIG)
    if shim := os.environ.get("OPH_RUN_OPENFOLD"):
        config["generation"]["generator"]["run_openfold_path"] = shim

    all_ligands = config["generation"]["generator"]["ligands"]
    batched = [name for names in BATCHES.values() for name in names]
    if sorted(batched) != sorted(all_ligands):
        raise RuntimeError(f"BATCHES {sorted(batched)} do not cover the config's ligands {sorted(all_ligands)}")

    log.info("phase 1: generate + validate, in %d batches", len(BATCHES))
    replicate_sets = []
    for batch, names in BATCHES.items():
        cfg = copy.deepcopy(config)
        generator = cfg["generation"]["generator"]
        generator["ligands"] = {n: all_ligands[n] for n in names}
        generator["generator_directory"] = f"{config['generation']['generator']['generator_directory']}_{batch}"
        log.info("  batch %s: %d queries -> %s", batch, len(names), generator["generator_directory"])
        pipeline = Pipeline.from_config_map(cfg, lower=Stage.GENERATOR, upper=Stage.VALIDATOR)
        part = get_gufe_data(run_prefect_ray(pipeline))
        if part is None:
            raise RuntimeError(f"batch {batch} produced no structures")
        replicate_sets.extend(part.replicate_sets)
        log.info("  batch %s done: %d replicate sets", batch, len(part.replicate_sets))

    # Merged before normalisation on purpose: the selector picks one pose per
    # ligand, and running it per batch would score each batch in isolation.
    # StructureSet raises on duplicate (sequence, ligand, smiles), so an
    # accidental overlap between batches fails here rather than silently.
    merged = StructureSet(replicate_sets)
    merged_ref = FSDataRefIO("validated_wave2.json").write(merged)
    if merged_ref is None:
        raise RuntimeError("could not persist the merged structure set")
    log.info("merged: %d replicate sets", len(merged.replicate_sets))

    log.info("phase 1b: normalize -> transform over all ligands at once")
    midstream = Pipeline.from_config_map(
        config, lower=Stage.NORMALIZER, upper=Stage.TRANSFORMATION, allow_partial=True
    )
    transformed: DataRef = run_prefect_ray(midstream, merged_ref)
    structures = get_gufe_data(transformed)
    if structures is None:
        raise RuntimeError("no transformed structures came back")
    log.info("phase 1b done: %d structures", len(structures))

    log.info("phase 2: pinning %d edges", len(EDGES))
    for a, b, err, exp in EDGES:
        log.info("  %s -> %s   openfe|err|=%.2f  exp ddG=%+.2f", a, b, err, exp)
    network = build_pinned_network(structures)
    log.info("phase 2 done: %d transformations (%d edges x 2 legs)", len(network.edges), len(EDGES))
    net_ref = FSDataRefIO("alchemical_network_wave2.json").write(network)
    if net_ref is None:
        raise RuntimeError("could not persist the pinned network")

    log.info("phase 3: simulate")
    downstream = Pipeline.from_config_map(
        config, lower=Stage.SIMULATOR, upper=Stage.SIMULATOR, allow_partial=True
    )
    results_ref = run_prefect_ray(downstream, net_ref)
    results = results_ref.get_data()
    if results is None:
        raise RuntimeError("no simulation results came back")
    log.info("phase 3 done: results at %s", results_ref.location)
    print(f"RESULT wave2 simulated {len(network.edges)} transformations")


if __name__ == "__main__":
    main()
