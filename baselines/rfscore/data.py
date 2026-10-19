import argparse
import pickle
from multiprocessing import Pool

import numpy as np
from Bio.PDB import PDBParser
from rdkit import Chem
from scipy.spatial import cKDTree

import paths
from baselines import common

CACHE = paths.WORK / "rfscore"
LIGAND, PROTEIN = [6, 7, 8, 9, 15, 16, 17, 35, 53], [6, 7, 8, 16]


def ligand_atoms(pdb_id, shift=None):
    """Atomic numbers and coordinates of the SDF's heavy atoms, in file order."""
    mol = next(m for m in Chem.SDMolSupplier(str(common.ligand_file(pdb_id)), sanitize=False, removeHs=False) if m)
    keep = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    pos = mol.GetConformer().GetPositions()[keep]
    return (np.array([mol.GetAtomWithIdx(i).GetAtomicNum() for i in keep]),
            pos if shift is None else pos + shift.double().numpy())


def counts(pdb_id, shift=None):
    """{residue id: 36 pair counts}, and the contacted pocket residues, nearest first."""
    lz, lpos = ligand_atoms(pdb_id, shift)
    model = next(PDBParser(QUIET=True).get_structure(pdb_id, common.protein_file(pdb_id)).get_models())
    periodic = Chem.GetPeriodicTable()
    pz, ppos, residue = [], [], []
    for residue_id, res in enumerate(model.get_residues()):
        for atom in res.get_atoms():
            z = periodic.GetAtomicNumber((atom.element or atom.name[0]).strip().title())
            if z in PROTEIN:
                pz.append(z)
                ppos.append(atom.coord)
                residue.append(residue_id)
    keep = np.isin(lz, LIGAND)
    lz, lpos = lz[keep], lpos[keep]
    pz, ppos, residue = np.array(pz), np.array(ppos, dtype=np.float64), np.array(residue)
    table = {}
    for i, hits in enumerate(cKDTree(lpos).query_ball_tree(cKDTree(ppos), 12.0)):
        for j in hits:
            if np.linalg.norm(lpos[i] - ppos[j]) < 12.0:
                row = table.setdefault(int(residue[j]), np.zeros(36))
                row[LIGAND.index(lz[i]) * 4 + PROTEIN.index(pz[j])] += 1
    ligand = common.read_ligand(pdb_id)
    if shift is not None:
        ligand = common.translated(ligand, shift)
    return table, common.contacts(pdb_id, ligand.GetConformer().GetPositions())


def build(pdb_id):
    try:
        return pdb_id, *counts(pdb_id)
    except Exception as error:
        return pdb_id, f"{type(error).__name__}: {error}"


def load(split):
    """{pdb_id: (pK, {residue id: counts}, contacted residues nearest first)}."""
    with open(CACHE / f"{split}.pkl", "rb") as f:
        return pickle.load(f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", nargs="+", default=["train", "val", "test"])
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    for split in args.split:
        rows = common.membership(split)
        with Pool(args.workers) as pool:
            built = pool.map(build, rows.pdb_id, chunksize=8)
        y = dict(zip(rows.pdb_id, rows.y))
        with open(CACHE / f"{split}.pkl", "wb") as f:
            pickle.dump({b[0]: (y[b[0]], *b[1:]) for b in built if len(b) == 3}, f)
        print(split, sum(len(b) == 3 for b in built), "complexes; skipped:", [b for b in built if len(b) == 2])
