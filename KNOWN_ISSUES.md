# Known issues

Pipeline defects found while running the OpenFE IndustryBenchmarks2024 systems
(JACS4 + Merck) through the full generate → plan → simulate → analyse pipeline
on Iris, starting 2026-11-26. Each entry records the symptom as it actually
appeared, the root cause, a reproducer, and what was done.

These are ordered by how much they cost, not by severity.

---

## 1. Formal charges are lost when a protonated ligand is written to PDB

**Status:** fixed 2026-11-27 (`core/structure.py`)

**Symptom.** Two unrelated-looking errors, both surfacing at the mapper, long
after the stage that caused them:

```
Explicit valence for atom # 26 N, 4, is greater than permitted
RadicalsNotSupportedError: Found 1 radical electrons on molecule
  [H][N]S(=O)(=O)c1c([H])c([H])c(Oc2...
```

**Root cause.** `ComplexProtonationTransformation._protonate_ligand` runs
Dimorphite-DL and then round-trips the result through a PDB block:

```python
mol = protonate_molecule(structure.to_rdkit_ligand_mol(), self._config.ph)
with io.StringIO(Chem.MolToPDBBlock(mol)) as buffer:
    ligand = mda.Universe(buffer, topology_format="PDB").atoms
```

PDB carries the atoms and the hydrogens. It does not carry formal charge
through this path. Dimorphite-DL's ionization therefore survives as a changed
hydrogen *count* with the charge stripped off. `to_rdkit_ligand_mol` then
re-perceives against the **neutral** config SMILES and `_attach_hydrogens`
grafts the ionized hydrogen count onto a neutral atom:

| Dimorphite-DL produced | perceived as | error |
| --- | --- | --- |
| sulfonamide `NH⁻` | neutral N, 1×S + 1×H | 1 radical electron |
| primary amine `NH₃⁺` | neutral N, 1×C + 3×H | valence 4 |

**Why it mattered.** Any ligand ionized at pH 7 failed perception and was
dropped, so the pipeline systematically excluded ionizable chemotypes. On
hif2a that was total: of 41 configured ligands, 10 were lost (2 at validation,
8 at mapping) and **every one of the 31 survivors was a carbon-substituted
sulfone with no ionizable nitrogen.** A benchmark statistic computed on that
subset would flatter the method for reasons unrelated to the method.

**Fix.** `_restore_formal_charges` in `core/structure.py`, called from
`_attach_hydrogens`. It compares each atom's attached hydrogen count against
the template's and sets the formal charge to the difference, restricted to N
and O and to a difference of exactly ±1.

Counting hydrogens rather than summing bond orders is deliberate: an aromatic
bond counts 1.5, so neutral pyrrole N-H sums to valence 4 and any
valence-based rule would charge it. Differences larger than ±1 are left to
fail loudly rather than be papered over.

**Reproducer.** Five cases, including the two real hif2a ligands that failed
and three neutral controls that must not acquire a charge:

```
PASS  252 sulfonamide          net charge -1 (want -1), radicals 0
PASS  165 primary amine        net charge +1 (want +1), radicals 0
PASS  155 neutral control      net charge +0 (want +0), radicals 0
PASS  amide N-H control        net charge +0 (want +0), radicals 0
PASS  carboxylic acid control  net charge +0 (want +0), radicals 0
```

**Still open.** The fix re-derives the charge rather than preserving it. The
cleaner repair is to stop losing it — either drop the PDB intermediate in
`_protonate_ligand`, or carry Dimorphite-DL's per-atom charges on the
`Structure`. Both change the `Structure` representation, which is
PDB/MDAnalysis-centric throughout.

---

## 2. A ligand with an aromatic N-H cannot be perceived from its pose

**Status:** fixed 2026-11-28 (`core/structure.py`)

**Symptom.** Every structure dropped by the validator, so the run dies at
`EmptyStructureSetError: StructureSet cannot be empty`:

```
could not perceive ligand '1a' from its pose:
  Can't kekulize mol.  Unkekulized atoms: 2 3 10 11 12 13 14 15 16
```

On tnks2 this was **all 27 ligands × 25 poses = 675 structures, 100%.** It also
killed hif2a ligands 164 and 266. The nine unkekulized atoms are an
indole/azaindole bicyclic.

**Root cause.** `to_rdkit_ligand_mol` clears hydrogen bookkeeping on every atom
after assigning bond orders from the template:

```python
for mol_atom in editable.GetAtoms():
    mol_atom.SetNoImplicit(False)
    mol_atom.SetNumExplicitHs(0)      # <-- also clears a pyrrole-type N-H
    mol_atom.SetNumRadicalElectrons(0)
mol = editable.GetMol()
Chem.SanitizeMol(mol)
```

A pyrrole-type aromatic nitrogen contributes two electrons to the ring and
**must keep its hydrogen** for the ring to kekulize. Clearing it makes the ring
unkekulizable.

**Reproducer.** Running just those four lines over a handful of SMILES
separates the two cases exactly — every aromatic N-H fails, every aromatic N
without one passes:

```
OK    c1ccccc1            aromatic N-H: no
FAIL  c1cc[nH]c1          aromatic N-H: yes
FAIL  c1ccc2[nH]ccc2c1    aromatic N-H: yes   (indole)
FAIL  c1ccc2[nH]cnc2c1    aromatic N-H: yes   (azaindole)
OK    c1ccncc1            aromatic N-H: no    (pyridine)
OK    Cn1cccc1            aromatic N-H: no    (N-methylpyrrole)
```

**Fix.** `_template_hydrogen_counts` in `core/structure.py`. The clearing loop
still zeroes every other atom -- that is what makes sanitization recompute
valences from the new bond orders -- but an **aromatic heteroatom** now takes
its hydrogen count from the matched template atom instead of zero.

The match has to be taken before `SanitizeMol`, since sanitization is the thing
that fails, so ring information comes from `Chem.FastFindRings` on a copy. No
match yields no counts, which is exactly the old behaviour, so a ligand whose
template does not match is no worse off than before.

The fix can only turn a failure into a success: the existing check that the
perceived SMILES equals the template's already guaranteed that anything which
*did* perceive was correct. So it cannot change cmet, hif2a or syk, whose
ligands all perceived cleanly.

**Reproducer.** Eight cases through the real `to_rdkit_ligand_mol`, each built
from SMILES, embedded, written to PDB and read back, with and without explicit
hydrogens (`deploy/kuberay/test_aromatic_nh_perception.py`):

```
case                       aromatic N-H  heavy only   with hydrogens
benzene                    False         ok           ok
pyridine                   False         ok           ok
N-methylpyrrole            False         ok           ok
pyrrole                    True          ok           ok
imidazole                  True          ok           ok
indole                     True          ok           ok
azaindole                  True          ok           ok
tnks2-like amide-indole    True          ok           ok
```

Before the fix every `aromatic N-H = True` row failed to kekulize and every
`False` row passed. The amide-indole case fails on exactly 9 atoms, which is
what tnks2's real error reported.

---

## 3. gufe cannot read a protonated N-terminal proline

**Status:** open. Upstream behaviour; needs a workaround here.

**Symptom.** pfkfb3 dies in `KartografMapper._extract_protein`:

```
ValueError: Unknown ion: H in residue PRO at index 1.
  gufe/components/proteincomponent.py:286 in _get_ion_charge
```

**Root cause.** pfkfb3's folded sequence begins `PLELTQSRVQ…`. After
`ComplexProtonationTransformation` the N-terminal proline carries a backbone
hydrogen named `H`. gufe's PDB reader has no template entry for it, falls
through to its ion lookup, and raises. Other systems are unaffected because
their N-terminal residue is not proline.

**Not related to the cofactor transplant.** pfkfb3 sets no
`cofactor_reference_ions`, so `_place_cofactors` returns `ions=None` and
`_extract_protein` takes exactly its pre-cofactor path. The cofactor placement
itself succeeded on this system — see the campaign note at the end.

---

## 4. One unperceivable ligand aborted the entire network

**Status:** fixed 2026-11-27 (`impl/mappers.py`)

**Symptom.** cmet and hif2a each lost a whole system — 23 and 39 ligands
respectively — because a single ligand failed perception inside
`_create_ligand_network`, which called `to_rdkit_ligand_mol()` in a bare loop.

The validators drop an unperceivable *pose*, but the transformations run
**after** validation and can leave a molecule RDKit or OpenFF refuses, so a
structure that validated cleanly can still be unusable at the mapper.

**Fix.** `_create_ligand_network` now skips an unperceivable ligand, logs it by
name, and emits a single summary line when the network is not the configured
set:

```
network is NOT the full ligand set: 8 of 39 ligands skipped (165, 251, ...)
```

It raises if fewer than two ligands survive. The guard also checks
`GetNumRadicalElectrons()` directly, because RDKit sanitizes a radical happily
while OpenFF rejects it deep inside `LigandNetwork` construction, where the
ligand's name is no longer available.

**This is a workaround, not a repair.** Every skipped ligand is one whose
chemistry was computed wrongly. The loud log is what keeps a silently shrunken
network — which still produces plausible statistics — from passing unnoticed.

---

## 5. A ligand name containing a space breaks every job list

**Status:** fixed 2026-11-28 (campaign scripts; the library has a share, below)

**Symptom.** Caught by `submit.sh`'s pre-flight, before anything was submitted:

```
MISSING edges/syk/rbfe_CHEMBL3264995_complex_docked
!! 27 unresolvable lines in jobs_syk_complex_neutral.txt; not submitting
```

27 of syk's 72 complex legs and all 6 charge legs resolved to files that do not
exist.

**Root cause.** Merck ligand names carry a space -- `CHEMBL3265015 flip`,
`CHEMBL3402761_1 redocked`. The transformation name is built from them and
`split_network.py` writes each transformation to `<name>.json`, so the edge
filename contains a space too:

```
edges/syk/rbfe_CHEMBL3259820_complex_CHEMBL3265015 flip_complex.json
```

A job line is `<target>/<edge>.json <repeat>`, and `submit.sh` plus all four
`40_leg_*.sbatch` parsed it with `REL=${LINE%% *}` -- cut at the FIRST space,
which truncates the name part-way through.

**Fix.** `${LINE%% *}` -> `${LINE% *}` in five places. The repeat is the last
field and is a bare integer, so cutting at the LAST space is exact.

**Why it nearly cost two days.** A leg script resolves its line when the TASK
starts, not at submission, so nothing would have failed up front. 33 of syk's
150 tasks would have died one at a time across two days on a missing file while
the other 117 ran normally, and the network would have looked merely incomplete
at analysis rather than misconfigured.

**The library's share.** fluvial puts the ligand name into the transformation
name unaltered, and these names are not filename-safe. Sanitising there, or
giving `Transformation` a filename-safe key, would stop this recurring in every
downstream script anyone writes against it.

---

## 6. A transplanted cofactor is counted as a ligand

**Status:** fixed 2026-11-28 (`core/simulation/simulator.py`)

**Symptom.** tnks2, immediately after the issue-2 fix let it reach the mapper:

```
ValueError: rbfe_1a_complex_8d_complex: expected one ligand per state,
            found ['1a', 'cofactors_molecule', 'cofactors_molecule1']
```

**Root cause.** `_ligand_names` selected on TYPE:

```python
return {c.name for c in system.get_components_of_type(SmallMoleculeComponent)}
```

A cofactor is a `SmallMoleculeComponent` too, so every cofactor counted as a
ligand. openfe's own generator keys them `cofactor1`, `cofactor2`, ... while the
ligand is keyed `ligand`, so the key is what separates them; the type does not.

**Three failures, one cause.** Only the first is loud:

| caller | effect |
| --- | --- |
| `mapper._validate` | rejects the network outright -- the error above |
| `analyzers.py:168` | `(ligand_a,) = _ligand_names(...)` raises on the unpack |
| `_ligand_components` | **silent.** A cofactor appears in every state, so the connectivity graph links every ligand through it and `DisconnectedNetworkError` can never fire |

The third is the dangerous one: a genuinely disconnected cofactor-bearing
network would have passed the check and produced free energies that are not
comparable across its fragments.

**Fix.** Exclude components whose key starts with openfe's `COFACTOR` label,
rather than selecting the `ligand` key. Excluding leaves every cofactor-free
system behaving exactly as before, which is all of jacs4.

**Reproducer.** `TestValidate::test_accepts_a_state_carrying_cofactors` in
`tests/test_impl_mappers.py`. Verified to fail without the fix with the real
message -- `found ['a', 'cofactors_molecule', 'cofactors_molecule1']` -- and the
two cofactors are given distinct names on purpose: reusing one collapses the
name SET to a single entry and the test passes against the bug.

---

## Campaign impact, 2026-11-27

Of the five Merck systems, co-folding succeeded 5/5 with zero errors; the plan
phase then produced 3 networks.

| system | outcome |
| --- | --- |
| syk | network built, no ligands lost |
| cmet | network built, 22 of 23 ligands (issue 1) |
| hif2a | network built, 31 of 41 ligands (issue 1) — **not usable for benchmark comparison**, see above |
| tnks2 | blocked by issue 2 |
| pfkfb3 | blocked by issue 3 |

The cofactor transplant added for tnks2 and pfkfb3 worked on its first run
against genuinely co-folded proteins. pfkfb3's three cofactors superposed over
431 alpha carbons at 2.41 Å RMSD and landed in contact with the protein
without clashing:

```
cofactor1  nearest protein 2.74 A | nearest ligand  4.73 A | contacts <4.5 A: 76
cofactor2  nearest protein 2.04 A | nearest ligand 32.57 A | contacts <4.5 A: 117
cofactor3  nearest protein 2.06 A | nearest ligand 13.79 A | contacts <4.5 A: 100
```

cofactor2's 32.6 Å separation from the ligand is correct, not a misplacement —
pfkfb3 is bifunctional and that cofactor belongs to the distal domain. tnks2's
path, which also transplants a structural Zn via `cofactor_reference_ions`, is
still untested because issue 2 stops it before the mapper.

---

## Campaign state, 2026-11-28

The charge fix (issue 1) is live on Iris and was verified on a compute node
before anything was planned against it.

**It recovered every ligand the bug had been dropping.** Replanning cmet and
hif2a under the fix produced zero `skipping unperceivable ligand` warnings,
where before there were 1 and 8:

| system | charges restored | ligands skipped (before -> after) | network |
| --- | --- | --- | --- |
| cmet | 13 ligands at +1 | 1 -> 0 | 1079 KB -> 1093 KB |
| hif2a | 2 at +1, 6 at -1 | 8 -> 0 | 605 KB -> 693 KB |

hif2a is the one that mattered: it was 31 of 39 ligands and every survivor was
a carbon-substituted sulfone with no ionisable nitrogen, which is why it was
marked unusable for benchmark comparison above. Its network is now the full
set, 76 transformations against the old 31-ligand network's far fewer, so that
caveat is lifted.

Submitted 2026-11-28, 510 tasks over 12 arrays:

| system | transformations | tasks | charge-changing |
| --- | --- | --- | --- |
| syk | 50 | 150 | 1 edge (2 legs) |
| cmet | 44 | 132 | 2 edges (4 legs) |
| hif2a | 76 | 228 | 2 edges (4 legs) |
| tnks2 | 52 | 156 | 1 edge (2 legs); unblocked by the issue-2 and issue-6 fixes |
| pfkfb3 | - | - | blocked by issue 3 |

syk was NOT replanned. The charge bug always fails loudly -- a valence error or
a radical -- and syk's plan completed with zero skipped ligands, so no syk
ligand was ionised and `_restore_formal_charges` cannot change its network.

The three complex arms ask for 28 + 28 + 16 GPUs plus the charge arms, against
a `gpu_qos` cap of 62 per user. The cap binds rather than the throttles, which
is intended -- an array throttled above the headroom takes every hole it is
offered -- but it means pending tasks sitting on `QOSMaxGRESPerUser` are the
cap working, not the arrays failing to start.

### tnks2, first run under the issue-2 fix

The kekulization fix did its job: **0 kekulize failures and 0 skipped ligands**,
against 675 of 675 structures lost before. 6 ligands had charges restored, the
ZN cofactor placed cleanly (1.83 A to the nearest protein atom, 16 contacts
under 4.5 A), all 351 ligand pairs mapped, and the charge-changing 1a -> 8d edge
was detected. It then died at `_validate` on issue 6, which is a different bug
in a later stage. With that fixed it replanned cleanly -- 864,815 byte network,
52 transformations, again 0 kekulize failures and 0 skipped ligands -- and its
156 tasks are submitted. tnks2 goes from "every one of 675 structures lost" to
a complete network.

### Solvent arm complete, 2026-11-28

All **315 of 315** solvent_neutral legs finished, across all four systems, with
zero failures:

| system | solvent legs | `dag_result.json` on disk |
|---|---|---|
| syk | 72 | 72 |
| cmet | 60 | 60 |
| hif2a | 108 | 108 |
| tnks2 | 75 | 75 |

No transformation is complete yet, because an RBFE edge needs its complex leg
too and none of those has run. 333 complex legs and 18 charge legs are queued.

Two things in this stretch were worth writing down, both monitoring traps
rather than code defects.

**A watcher that summed three of four targets read a finished arm as a stalled
one.** The result count plateaued at 240 while legs kept leaving `RUNNING`,
which is exactly the signature of legs dying without writing a result. It was
not: 72 + 60 + 108 = 240 is the first three systems, complete, and tnks2's 75
were outside the hardcoded list. The probe now globs `work/*/simulations`.
A counter that cannot see part of its subject reports the part it can see as
the whole, and a complete arm and a dead arm then look identical.

**An idle queue with free GPUs is fairshare, not misconfiguration.** With 175
GPUs free in the partition and nothing of ours running, `sprio` reads:

```
FAIRSHARE = 159 / 10000      FairShare factor 0.0159, RawUsage 57.6M
AGE       =  25 / 1000  ..  46 / 1000
```

Fairshare carries weight 10000 and we were drawing 159 of it, having just spent
315 legs of GPU time; the free GPUs were on nodes flagged PLANNED, reserved by
backfill for higher-priority users. The walltime probe came back **flat** at
every wall from 12 h down to 30 min -- a second time -- so hole size is not the
constraint and trimming would buy nothing while risking legs that cannot
resume. There is no lever for this one; it decays with age and time.

The one thing that was genuinely under-set was a throttle: hif2a's complex arm
had 108 legs capped at 16, the largest arm with the tightest limit, and two
hif2a charge arms were capped below their own task counts (5 and 4 against 6).
Raised to 28/6/6. complex_neutral throttles now sum to 112 against the 62-GPU
cap, so the cap binds and every array takes every hole it is offered.
