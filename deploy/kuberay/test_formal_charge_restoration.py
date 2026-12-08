"""End-to-end check of the charge restoration, on the real hif2a ligands that failed."""
import io, sys
import numpy as np
import MDAnalysis as mda
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.rdDetermineBonds import DetermineConnectivity
from rdkit.Geometry import Point3D
from openplaceholder.core.structure import _attach_hydrogens

CASES = [
    # (name, neutral config SMILES, atom to ionize, how, expected net charge)
    ("252 sulfonamide", "N#Cc1cc(F)cc(Oc2ccc(S(N)(=O)=O)c3c2CC(F)(F)[C@H]3O)c1", "deprotonate", -1),
    ("165 primary amine", "CS(=O)(=O)c1ccc(Oc2cc(F)cc(C#N)c2)c2c1[C@H](N)C(F)(F)C2", "protonate", +1),
    ("155 neutral control", "N#Cc1cc(F)cc(Oc2ccc(S(=O)(=O)C(F)F)c3c2CC[C@H]3O)c1", "none", 0),
    ("amide N-H control", "CC(=O)Nc1ccccc1", "none", 0),
    ("carboxylic acid control", "OC(=O)c1ccccc1", "none", 0),
]

def ionize(mol, how):
    """Change the hydrogen count on the first sulfonamide/amine N, as Dimorphite-DL would,
    then drop the formal charge, as the PDB round-trip does."""
    if how == "none":
        return mol
    editable = Chem.RWMol(mol)
    target = next(a for a in editable.GetAtoms()
                  if a.GetAtomicNum() == 7 and a.GetTotalNumHs(includeNeighbors=True) >= 2
                  and not a.GetIsAromatic())
    if how == "deprotonate":
        h = next(n for n in target.GetNeighbors() if n.GetAtomicNum() == 1)
        editable.RemoveAtom(h.GetIdx())
    else:
        conf = editable.GetConformer()
        pos = np.array(conf.GetAtomPosition(target.GetIdx()))
        idx = editable.AddAtom(Chem.Atom(1))
        editable.AddBond(target.GetIdx(), idx, Chem.BondType.SINGLE)
        conf.SetAtomPosition(idx, Point3D(*(pos + np.array([0.0, 0.0, 1.01]))))
    return editable.GetMol()

failures = 0
for name, smiles, how, expected in CASES:
    template = Chem.MolFromSmiles(smiles)
    mol = Chem.AddHs(template)
    AllChem.EmbedMolecule(mol, randomSeed=0xf00d)
    mol = ionize(mol, how)
    # the PDB round-trip: coordinates and hydrogens survive, formal charge does not
    for a in mol.GetAtoms():
        a.SetFormalCharge(0)
        a.SetNoImplicit(True)
    universe = mda.Universe(io.StringIO(Chem.MolToPDBBlock(mol)), topology_format="PDB")
    heavy = universe.atoms.select_atoms("not element H")
    hydrogens = universe.atoms.select_atoms("element H")

    # rebuild exactly as to_rdkit_ligand_mol does
    editable, conf = Chem.RWMol(), Chem.Conformer(len(heavy))
    for i, atom in enumerate(heavy):
        editable.AddAtom(Chem.Atom(atom.element))
        conf.SetAtomPosition(i, Point3D(*atom.position.astype(float)))
    editable.AddConformer(conf)
    perceived = editable.GetMol()
    DetermineConnectivity(perceived)
    perceived = AllChem.AssignBondOrdersFromTemplate(template, perceived)
    e2 = Chem.RWMol(perceived)
    for a in e2.GetAtoms():
        a.SetNoImplicit(False); a.SetNumExplicitHs(0); a.SetNumRadicalElectrons(0)
    perceived = e2.GetMol()
    Chem.SanitizeMol(perceived)

    try:
        out = _attach_hydrogens(perceived, heavy, hydrogens, template)
        got = Chem.GetFormalCharge(out)
        rad = sum(a.GetNumRadicalElectrons() for a in out.GetAtoms())
        ok = got == expected and rad == 0
        print(f"  {'PASS' if ok else 'FAIL'}  {name:22} net charge {got:+d} (want {expected:+d}), radicals {rad}")
        failures += not ok
    except Exception as exc:
        print(f"  FAIL  {name:22} raised {type(exc).__name__}: {exc}")
        failures += 1

print("\nALL PASS" if not failures else f"\n{failures} FAILED")
sys.exit(1 if failures else 0)
