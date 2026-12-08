"""End-to-end check that an aromatic N-H ligand can be perceived from its pose.

Calls the real Structure.to_rdkit_ligand_mol. A pyrrole-type aromatic nitrogen
donates two electrons to the ring and a pyridine-type one donates one; the only
thing telling them apart is whether the nitrogen carries a hydrogen. Zeroing
that count left kekulization no way to choose, and every ligand with an
aromatic N-H died with "Can't kekulize mol" -- which took out all 675 of
tnks2's structures and two hif2a ligands.

The pyridine / N-methylpyrrole / benzene cases are the controls: they have no
aromatic N-H, they always worked, and they must keep working.
"""
import base64
import sys

from rdkit import Chem
from rdkit.Chem import AllChem

from openplaceholder.core.structure import LigandPerceptionError, Structure

CASES = [
    # (name, SMILES, has an aromatic N-H)
    ("benzene", "c1ccccc1", False),
    ("pyridine", "c1ccncc1", False),
    ("N-methylpyrrole", "Cn1cccc1", False),
    ("pyrrole", "c1cc[nH]c1", True),
    ("imidazole", "c1c[nH]cn1", True),
    ("indole", "c1ccc2[nH]ccc2c1", True),
    ("azaindole", "c1ccc2[nH]cnc2c1", True),
    ("tnks2-like amide-indole", "O=C(Nc1ccc2[nH]ccc2c1)c1ccccc1", True),
]


def structure_for(name: str, smiles: str, keep_hydrogens: bool) -> Structure:
    template = Chem.MolFromSmiles(smiles)
    mol = Chem.AddHs(template)
    if AllChem.EmbedMolecule(mol, randomSeed=0xBEEF) != 0:
        raise RuntimeError(f"could not embed {name}")
    if not keep_hydrogens:
        mol = Chem.RemoveHs(mol)
    pdb = Chem.MolToPDBBlock(mol)
    return Structure(
        sequence="",
        ligand_smiles=smiles,
        ligand_name=name,
        structure_format="PDB",
        structure_data=base64.b64encode(pdb.encode()).decode(),
    )


failures = 0
print(f"{'case':<26} {'aromatic N-H':<13} {'heavy only':<22} {'with hydrogens'}")
for name, smiles, has_nh in CASES:
    results = []
    for keep in (False, True):
        try:
            mol = structure_for(name, smiles, keep).to_rdkit_ligand_mol()
            # the hydrogen-bearing path returns explicit Hs; compare skeletons
            got = Chem.MolToSmiles(Chem.RemoveHs(mol), isomericSmiles=False)
            want = Chem.MolToSmiles(Chem.MolFromSmiles(smiles), isomericSmiles=False)
            radicals = sum(a.GetNumRadicalElectrons() for a in mol.GetAtoms())
            if got != want:
                results.append(f"WRONG {got[:28]}")
            elif radicals:
                results.append(f"RADICALS {radicals}")
            else:
                results.append("ok")
        except (LigandPerceptionError, Exception) as exc:
            results.append(f"FAIL {str(exc)[:30]}")
    if any(r != "ok" for r in results):
        failures += 1
    print(f"{name:<26} {str(has_nh):<13} {results[0]:<22} {results[1]}")

print()
print(f"{len(CASES) - failures}/{len(CASES)} cases perceive correctly, both with and without hydrogens")
sys.exit(1 if failures else 0)
