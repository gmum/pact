import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Geometry import Point3D
from scipy.spatial import cKDTree

import paths
from baselines import rigid

RDLogger.DisableLog("rdApp.*")
POCKET, CONTACT, METAL_CUTOFF = 6.0, 5.0, 3.6
METALS = {12, 20, 25, 26, 27, 28, 29, 30}
K_VALUES = (1, 3, 5, 8)


def membership(split):
    """LP-PDBbind complexes of one split and their pK: train CL1, val and test CL2, none covalent."""
    table = pd.read_csv(paths.need("lp_pdbbind/LP_PDBBind.csv"))
    flag = lambda column: table[column].astype(str).str.strip().str.lower().isin({"true", "1", "yes"})
    keep = table.new_split.astype(str).str.strip().str.lower().eq(split) & flag("CL1" if split == "train" else "CL2")
    rows = table[keep & ~flag("covalent")]
    return pd.DataFrame({"pdb_id": rows.pdb_id.astype(str).str.strip().str.lower(),
                         "y": rows.value}).reset_index(drop=True)


def cohort(first_draw=False):
    """The 250-complex cohort; CheapNet, CENsible and LINKER used its first draw, with 4km2 in place of 5oaj."""
    return paths.need(f"cohorts/ids_250{'_first_draw' if first_draw else ''}.txt").read_text().split()


@lru_cache(maxsize=1)
def residue_names():
    """{pdb_id: {residue id: "chain:RES:number:..."}}: the residues every model is compared on."""
    return json.loads(paths.need("prolif/residue_map.json").read_text())


@lru_cache(maxsize=1)
def external():
    """{"<set>__<code>": (set, pK, ligand file, protein file)} of the external sets."""
    root = paths.SOURCES
    bdb, mpro, egfr = (pd.read_csv(root / f) for f in ("BDB2020+/BDB2020+.csv", "mpro/info.csv", "EGFR/info.csv"))
    rows = [("BDB2020+", c, y, f"BDB2020+/dataset/{c}/ligand.sdf", f"BDB2020+/dataset/{c}/protein.pdb")
            for c, y in zip(bdb.pdbid, bdb.pKa)]
    rows += [("Mpro", c, y, f"mpro/{c}/ligand.sdf", f"mpro/{c}/protein.pdb") for c, y in zip(mpro.pdbid, mpro.pKa_full)]
    rows += [("EGFR", c, y, f"EGFR/ligand_addH/{c}_with_H.sdf", f"EGFR/protein/{c}.pdb")
             for c, y in zip(egfr.pdbids, egfr.value)]
    return {f"{s}__{c}": (s, float(y), root / ligand, root / protein) for s, c, y, ligand, protein in rows}


def ligand_file(pdb_id):
    return external()[pdb_id][2] if "__" in pdb_id else paths.PDBBIND / pdb_id / f"{pdb_id}_ligand.sdf"


def protein_file(pdb_id):
    return external()[pdb_id][3] if "__" in pdb_id else paths.PDBBIND / pdb_id / f"{pdb_id}_protein.pdb"


def prepare(mol):
    """Sanitize, or else perceive rings, conjugation, hybridisation and aromaticity one by one."""
    mol.UpdatePropertyCache(strict=False)
    try:
        Chem.SanitizeMol(mol)
        return mol
    except Exception:
        pass
    for step in (Chem.GetSymmSSSR, Chem.rdmolops.SetConjugation, Chem.rdmolops.SetHybridization,
                 Chem.rdmolops.SetAromaticity):
        try:
            step(mol)
        except Exception:
            pass
    mol.UpdatePropertyCache(strict=False)
    return mol


def heavy(mol):
    """Without any hydrogen, charged or labelled ones included."""
    editable = Chem.RWMol(mol)
    for index in sorted((a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() <= 1), reverse=True):
        editable.RemoveAtom(index)
    out = editable.GetMol()
    out.UpdatePropertyCache(strict=False)
    return out


def read_ligand(pdb_id):
    mol = next((m for m in Chem.SDMolSupplier(str(ligand_file(pdb_id)), sanitize=False, removeHs=False) if m), None)
    if mol is None or not mol.GetNumConformers():
        raise ValueError("unreadable ligand")
    mol = prepare(mol)
    try:
        mol = Chem.RemoveHs(mol, sanitize=False)
    except Exception:
        pass
    return heavy(mol)


def translated(ligand, shift):
    moved = Chem.Mol(ligand)
    conformer = moved.GetConformer()
    for i, p in enumerate(conformer.GetPositions()):
        conformer.SetAtomPosition(i, Point3D(*(p + shift.double().numpy())))
    return moved


def moved_mol2(pdb_id, draws=4):
    """The ligand's mol2 file after each of four 0.10 A rigid moves, only its coordinates rewritten."""
    lines = ligand_file(pdb_id).with_suffix(".mol2").read_text().splitlines(keepends=True)
    rows, inside = [], False
    for i, line in enumerate(lines):
        if line.strip().startswith("@<TRIPOS>"):
            inside = line.strip() == "@<TRIPOS>ATOM"
        elif inside and len(line.split()) >= 6:
            rows.append(i)
    coords = torch.tensor([[float(v) for v in lines[i].split()[2:5]] for i in rows], dtype=torch.float64)
    generator = rigid.rotation_stream(pdb_id, 0.10)
    out = []
    for _ in range(draws):
        moved = rigid.rotate_and_translate(coords, torch.ones(len(rows), dtype=torch.bool), 0.10, generator)
        text = list(lines)
        for i, xyz in zip(rows, moved.tolist()):
            pieces = re.split(r"(\S+)", text[i])
            pieces[5], pieces[7], pieces[9] = (f"{v:.4f}" for v in xyz)
            text[i] = "".join(pieces)
        out.append("".join(text))
    return out


def pocket(pdb_id, ligand_pos):
    """Residues with a heavy atom within 6 A of the ligand, and metal residues within 3.6 A, as (residue id, name,
    is amino acid, [(atom name, element, Z, coordinates)]); ids count the first model's residues in file order."""
    from Bio.PDB import PDBParser
    from Bio.PDB.Polypeptide import is_aa

    model = next(PDBParser(QUIET=True).get_structure(pdb_id, protein_file(pdb_id)).get_models())
    periodic = Chem.GetPeriodicTable()
    ligand_pos = np.asarray(ligand_pos, dtype=np.float32)
    kept = []
    for residue_id, residue in enumerate(model.get_residues()):
        atoms = []
        for atom in residue.get_atoms():
            element = (atom.element or atom.name[0]).strip().title()
            z = periodic.GetAtomicNumber(element)
            if z > 1:
                atoms.append((atom.name, element, z, atom.coord))
        if not atoms:
            continue
        coords = np.asarray([a[3] for a in atoms], dtype=np.float32)
        distance = float(np.sqrt(((coords[:, None] - ligand_pos[None]) ** 2).sum(-1, dtype=np.float32)).min())
        amino = bool(is_aa(residue, standard=False))
        metal = any(a[2] in METALS for a in atoms)
        if (amino and distance <= POCKET) or (not amino and metal and distance <= METAL_CUTOFF):
            kept.append((residue_id, residue.resname.strip().upper(), amino, atoms))
    if not kept:
        raise ValueError("empty pocket")
    return kept


def record(serial, name, resname, number, coord, element, hetatm):
    name = name.strip()[:4]
    padded = f" {name:<3}" if len(name) < 4 and len(element.strip()) < 2 else f"{name:<4}"
    return (f"{'HETATM' if hetatm else 'ATOM  '}{serial:>5} {padded} {resname[:3]:>3} A{number:>4}    "
            f"{coord[0]:>8.3f}{coord[1]:>8.3f}{coord[2]:>8.3f}  1.00  0.00          {element.strip().upper():>2}")


def pocket_mol(pdb_id, ligand_pos):
    """The pocket as an RDKit molecule, and each atom's residue id."""
    residues = pocket(pdb_id, ligand_pos)
    lines, serial = [], 0
    for order, (_, resname, amino, atoms) in enumerate(residues):
        for name, element, _, coord in atoms:
            serial += 1
            lines.append(record(serial, name, resname, order + 1, coord, element, hetatm=not amino))
    mol = Chem.MolFromPDBBlock("\n".join(lines) + "\nEND\n", removeHs=True, sanitize=False)
    if mol is None:
        raise ValueError("unreadable pocket")
    mol = heavy(prepare(mol))
    return mol, [residues[a.GetPDBResidueInfo().GetResidueNumber() - 1][0] for a in mol.GetAtoms()]


def pdb_residues(path):
    """{(chain, hetero flag, number, insertion code): residue id} of a PDB file's first model, numbered in Biopython's
    order, and its heavy atoms (first altloc) as (coordinates, residue key)."""
    chains, atoms = {}, []
    for line in Path(path).read_text().splitlines():
        if line.startswith("ENDMDL"):
            break
        if not line.startswith(("ATOM  ", "HETATM")):
            continue
        name = line[17:20].strip()
        key = (line[21], " " if line.startswith("ATOM") else "W" if name in ("HOH", "WAT") else f"H_{name}",
               int(line[22:26]), line[26])
        chains.setdefault(key[0], {}).setdefault(key, None)
        element = line[76:78].strip().upper()
        if line[16] in " A" and element != "H" and (element or not line[12:16].strip().startswith("H")):
            atoms.append(((float(line[30:38]), float(line[38:46]), float(line[46:54])), key))
    number = {key: i for i, key in enumerate(k for residues in chains.values() for k in residues)}
    return number, atoms


def residue_of(pdb_id, positions, path=None, tolerance=0.3):
    """The residue id of the heavy atom nearest each position, which must lie within `tolerance` A and be unique."""
    number, _ = pdb_residues(protein_file(pdb_id))
    _, atoms = pdb_residues(path or protein_file(pdb_id))
    distance, index = cKDTree(np.array([a[0] for a in atoms])).query(np.asarray(positions))
    if distance.max() > tolerance or len(set(index)) != len(index):
        raise ValueError("atoms do not match the PDB file")
    return [number.get(atoms[i][1], -1) for i in index]


def nearest(residue, distance):
    """Residue ids by their closest contact."""
    closest = {}
    for r, d in zip(residue, distance):
        closest[r] = min(d, closest.get(r, d))
    return [r for r, _ in sorted(closest.items(), key=lambda item: item[1])]


def contacts(pdb_id, ligand_pos):
    """Pocket residues within 5 A of the ligand, nearest first."""
    ligand_pos = np.asarray(ligand_pos, dtype=np.float32)
    residue, distance = [], []
    for residue_id, _, _, atoms in pocket(pdb_id, ligand_pos):
        d = np.sqrt(((np.asarray([a[3] for a in atoms], dtype=np.float32)[:, None] - ligand_pos[None]) ** 2).sum(-1))
        if (d < CONTACT).any():
            residue.append(residue_id)
            distance.append(float(d.min()))
    return nearest(residue, distance)


def removal_jobs(single, near):
    """(rule, k, residues, claimed) of the top-k residues by |single-residue effect| and of the k nearest."""
    if len(single) < 2:
        return []
    ids = np.array(sorted(single), dtype=np.int64)
    values = np.array([single[int(i)] for i in ids])
    order = np.argsort(-np.abs(values))
    ids, values = ids[order], values[order]
    jobs = []
    for k in K_VALUES:
        if k <= len(ids):
            jobs.append(("top", k, ids[:k].tolist(), float(values[:k].sum())))
            jobs.append(("nearest", k, near[:k], float(sum(single.get(int(r), 0.0) for r in near[:k]))))
    return jobs
