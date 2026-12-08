import logging
from dataclasses import dataclass
from io import StringIO
from pathlib import Path

import MDAnalysis as mda
import numpy as np
import openfe
from gufe import AlchemicalNetwork, LigandNetwork
from MDAnalysis.analysis import align
from MDAnalysis.lib.util import convert_aa_code
from openfe.setup.alchemical_network_planner import RBFEAlchemicalNetworkPlanner
from openff.units import unit
from rdkit import Chem

from openplaceholder.core.assembly.mapper import Mapper, MapperConfigBase
from openplaceholder.core.structure import LigandPerceptionError, Structure, StructureSeries

logger = logging.getLogger(__name__)

# A prepared benchmark PDB names a terminal cap's carbon "CA", so caps would
# otherwise enter a CA superposition as though they were residues. A co-folded
# protein has no caps, so including them would also make the two atom counts
# disagree. MDAnalysis counts ACE and NME as protein but not NMA, so neither
# "protein" nor "not protein" excludes the whole set on its own.
_CAP_RESNAMES = ("ACE", "NME", "NMA", "NHE")


class CofactorPlacementError(Exception):
    """Raised when transplanted cofactors do not land where they should."""


def _residue_ca(protein: mda.AtomGroup) -> mda.AtomGroup:
    """The alpha carbons of real residues, caps excluded."""
    return protein.select_atoms(f"name CA and not resname {' '.join(_CAP_RESNAMES)}")


def _heavy(atoms: mda.AtomGroup) -> mda.AtomGroup:
    """Non-hydrogen atoms, for distance checks.

    Masses are used rather than names because a co-folded pose carries generic
    atom names ("C11", "CL1") that a name pattern mistakes for hydrogens.
    """
    return atoms[atoms.masses > 2.0]


def _one_letter(atoms: mda.AtomGroup) -> str:
    codes = []
    for resname in atoms.resnames:
        try:
            codes.append(convert_aa_code(resname))
        except ValueError:
            codes.append("X")
    return "".join(codes)


@dataclass(frozen=True)
class LOMAPMapperConfig(MapperConfigBase): ...


class LOMAPMapper(Mapper):
    _config: LOMAPMapperConfig

    def _setup(self) -> None:
        pass

    def _map(self, structures: StructureSeries) -> AlchemicalNetwork:
        _ = structures
        raise NotImplementedError


def _superpose_onto(source: mda.AtomGroup, target: mda.AtomGroup) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Rigid transform carrying ``source``'s frame onto ``target``'s.

    Matched positionally on alpha carbons, which is exact here rather than a
    heuristic: a co-folded protein is folded FROM the reference's resolved
    residues, so residue *i* of one is residue *i* of the other. The sequences
    are compared before the fit so a drifted config fails here, loudly, instead
    of silently fitting the wrong residues onto each other.
    """
    source_ca, target_ca = _residue_ca(source), _residue_ca(target)
    if len(source_ca) != len(target_ca):
        raise CofactorPlacementError(
            f"cannot place cofactors: the reference structure has {len(source_ca)} residues "
            f"and the co-folded protein has {len(target_ca)}. The config's sequence must be "
            f"the reference's resolved residues, caps dropped."
        )
    if (source_seq := _one_letter(source_ca)) != (target_seq := _one_letter(target_ca)):
        mismatches = [i for i, (a, b) in enumerate(zip(source_seq, target_seq)) if a != b]
        raise CofactorPlacementError(
            f"cannot place cofactors: reference and co-folded sequences differ at "
            f"{len(mismatches)} of {len(source_seq)} positions (first at index {mismatches[0]})."
        )

    source_centre = source_ca.positions.mean(axis=0)
    target_centre = target_ca.positions.mean(axis=0)
    rotation, rmsd = align.rotation_matrix(source_ca.positions - source_centre, target_ca.positions - target_centre)
    return np.asarray(rotation), source_centre, target_centre, float(rmsd)


def _apply(coordinates: np.ndarray, rotation: np.ndarray, source_centre: np.ndarray, target_centre: np.ndarray) -> np.ndarray:
    return (coordinates - source_centre) @ rotation.T + target_centre


def _check_placement(name: str, placed: np.ndarray, protein: np.ndarray, ligand: np.ndarray, low: float, high: float) -> None:
    """Reject a cofactor that landed inside an atom or out in bulk solvent."""
    to_protein = np.linalg.norm(placed[:, None, :] - protein[None, :, :], axis=-1)
    nearest_protein = float(to_protein.min())
    contacts = int((to_protein < high).sum())
    nearest_ligand = float(np.linalg.norm(placed[:, None, :] - ligand[None, :, :], axis=-1).min())

    logger.info(
        "  cofactor %-28s nearest protein %5.2f A | nearest ligand %5.2f A | contacts <%.1f A: %d",
        name, nearest_protein, nearest_ligand, high, contacts,
    )
    if nearest_protein < low or nearest_ligand < low:
        raise CofactorPlacementError(
            f"cofactor '{name}' clashes after placement: nearest protein atom {nearest_protein:.2f} A, "
            f"nearest ligand atom {nearest_ligand:.2f} A, below the {low:.2f} A floor."
        )
    if contacts == 0:
        raise CofactorPlacementError(
            f"cofactor '{name}' has no protein heavy atom within {high:.1f} A after placement; "
            f"it is in bulk solvent, not in its site."
        )


@dataclass(frozen=True)
class KartografMapperConfig(MapperConfigBase):
    # A cofactor's coordinates belong to the experimental structure it was
    # taken from, never to a co-folded pose, so the two paths go together: the
    # SDF holds the molecules and the PDB fixes the frame they are in. Unset,
    # nothing below runs and the network is planned exactly as before.
    cofactors_sdf: str | None = None
    cofactor_reference_pdb: str | None = None
    # MDAnalysis selection, within the reference PDB, for ions belonging to the
    # PROTEIN rather than to the cofactor list. A structural metal is typed by
    # the protein force field; handing it to the small-molecule force field
    # instead would fail, and dropping it would change the site's charge.
    cofactor_reference_ions: str | None = None
    # placed closer than this to a protein or ligand heavy atom is a clash;
    # no protein heavy atom within the larger distance means bulk solvent
    cofactor_min_contact: float = 1.6
    cofactor_max_contact: float = 4.5


class KartografMapper(Mapper):
    """A Mapper that uses the Kartograf atom mapper for network planning."""

    _config: KartografMapperConfig

    def _setup(self) -> None:
        pass

    def _map(self, structures: StructureSeries) -> AlchemicalNetwork:
        ligand_network: LigandNetwork = self._create_ligand_network(structures)
        solvent = openfe.SolventComponent(
            ion_concentration=0.15 * unit.molar,
            positive_ion="Na",
            negative_ion="Cl",
            neutralize=True,
        )
        reference_structure = structures.series[0]
        cofactors, ions = self._place_cofactors(reference_structure)
        protein: openfe.ProteinComponent = self._extract_protein(reference_structure, ions)
        # This chooses RelativeHybridTopologyProtocol, along with its
        # default settings, by default
        planner = RBFEAlchemicalNetworkPlanner()
        alchemical_network = planner(
            ligands=ligand_network.nodes,
            solvent=solvent,
            protein=protein,
            cofactors=cofactors or None,
        )
        return alchemical_network

    def _place_cofactors(
        self, structure: Structure
    ) -> tuple[list[openfe.SmallMoleculeComponent], mda.AtomGroup | None]:
        """Carry the reference structure's cofactors into this pose's frame.

        Returns the molecules destined for the small-molecule force field and,
        separately, any ions that belong to the protein. Both are empty when
        the config asks for no cofactors.
        """
        config = self._config
        if not config.cofactors_sdf and not config.cofactor_reference_ions:
            return [], None
        if not config.cofactor_reference_pdb:
            raise CofactorPlacementError(
                "cofactors were requested but cofactor_reference_pdb is unset; "
                "a cofactor's coordinates are meaningless without the frame they came from."
            )

        reference = mda.Universe(str(Path(config.cofactor_reference_pdb)))
        protein_atoms = structure.protein_atoms()
        rotation, source_centre, target_centre, rmsd = _superpose_onto(
            reference.select_atoms("protein"), protein_atoms
        )
        logger.info(
            "placing cofactors: %d alpha carbons superposed onto the co-folded protein, RMSD %.2f A",
            len(_residue_ca(protein_atoms)), rmsd,
        )

        protein_heavy = _heavy(protein_atoms).positions
        ligand_heavy = _heavy(structure.ligand_atoms()).positions
        limits = (config.cofactor_min_contact, config.cofactor_max_contact)

        cofactors = []
        if config.cofactors_sdf:
            supplier = Chem.SDMolSupplier(str(Path(config.cofactors_sdf)), removeHs=False, sanitize=True)
            for index, mol in enumerate(supplier):
                if mol is None:
                    raise CofactorPlacementError(f"entry {index} of {config.cofactors_sdf} could not be parsed")
                name = mol.GetProp("_Name") if mol.HasProp("_Name") else f"cofactor_{index}"
                conformer = mol.GetConformer()
                placed = _apply(np.asarray(conformer.GetPositions()), rotation, source_centre, target_centre)
                for atom_index, position in enumerate(placed):
                    conformer.SetAtomPosition(atom_index, position.tolist())
                heavy = placed[[a.GetAtomicNum() > 1 for a in mol.GetAtoms()]]
                _check_placement(name, heavy, protein_heavy, ligand_heavy, *limits)
                cofactors.append(openfe.SmallMoleculeComponent(mol, name=name))

        ions = None
        if config.cofactor_reference_ions:
            selected = reference.select_atoms(config.cofactor_reference_ions)
            if not len(selected):
                raise CofactorPlacementError(
                    f"cofactor_reference_ions selected no atoms in {config.cofactor_reference_pdb}"
                )
            ions = mda.Merge(selected).atoms
            ions.positions = _apply(selected.positions, rotation, source_centre, target_centre)
            for ion in ions:
                _check_placement(f"{ion.resname} (protein ion)", ion.position[None, :], protein_heavy, ligand_heavy, *limits)

        return cofactors, ions

    @staticmethod
    def _extract_protein(structure: Structure, extra: mda.AtomGroup | None = None) -> openfe.ProteinComponent:
        """Construct a ProteinComponent from the Structure's embedded structure data.

        ``extra`` is merged in before writing: a structural ion is part of the
        protein as far as the force field is concerned.
        """
        protein_atoms = structure.protein_atoms()
        if extra is not None:
            protein_atoms = mda.Merge(protein_atoms, extra).atoms
        buffer = StringIO()
        with mda.Writer(buffer, format="PDB", n_atoms=len(protein_atoms)) as writer:
            writer.write(protein_atoms)
            buffer.seek(0)
            contents = openfe.ProteinComponent.from_pdb_file(buffer)
        return contents

    @staticmethod
    def _create_ligand_network(structures: StructureSeries) -> LigandNetwork:
        """Create a ligand network from a StructureSeries.

        Ligands contained in the structures are extracted, converted
        to SmallMoleculeComponents, and used to plan a LigandNetwork
        using the Kartograf atom mapper.

        A ligand RDKit cannot perceive is skipped, not fatal. The validators
        drop an unperceivable POSE, but a transformation downstream of them can
        still leave a molecule RDKit refuses, and one such ligand out of twenty
        otherwise costs the whole system. The resulting network is then not the
        configured ligand set, which is a change to what is being measured, so
        it is logged at warning level with the names.
        """
        ligands, skipped = [], []
        logger.debug("building ligand network from %d structures", len(structures))
        for structure in structures.iter_series():
            try:
                mol = structure.to_rdkit_ligand_mol()
                # RDKit sanitizes a radical happily; OpenFF refuses it, and it
                # refuses it deep inside LigandNetwork construction where the
                # name is already lost. An unpaired electron here means a
                # hydrogen was added or removed without the matching formal
                # charge, so the protonation state is wrong, not just awkward.
                radicals = sum(a.GetNumRadicalElectrons() for a in mol.GetAtoms())
                if radicals:
                    raise LigandPerceptionError(
                        f"perceived with {radicals} radical electron(s), so its protonation "
                        f"state is wrong and OpenFF cannot parse it"
                    )
            except LigandPerceptionError as exc:
                skipped.append(structure.ligand_name)
                logger.warning("skipping unperceivable ligand %s: %s", structure.ligand_name, exc)
                continue
            ligands.append(openfe.SmallMoleculeComponent(mol, name=structure.ligand_name))

        if skipped:
            logger.warning("network is NOT the full ligand set: %d of %d ligands skipped (%s)",
                           len(skipped), len(skipped) + len(ligands), ", ".join(sorted(skipped)))
        if len(ligands) < 2:
            raise LigandPerceptionError(
                f"only {len(ligands)} ligand(s) survived perception, a network needs at least 2"
            )

        mappers = [openfe.setup.KartografAtomMapper()]
        scorer = openfe.lomap_scorers.default_lomap_score

        # TODO: try generate_lomap_network
        network = openfe.ligand_network_planning.generate_minimal_spanning_network(
            ligands=ligands,
            mappers=mappers,
            scorer=scorer,
        )
        return network
